//! Binding of `cytoplex.sink_modalities` (issue 56): several plans written into one store.
//!
//! Does: check every input before anything runs; for `cells="shared"` find the cells that all
//! plans keep; then run the plans one after another, each into its modality of one
//! [`StoreWriter`], so the peak memory is that of the largest, and finish the root, which puts
//! the whole store at its path at once. A plan that gives the shared cells in another order than
//! the store takes is written to a temporary store first and copied from there in the store's
//! order ([`write_reordered`]).
//!
//! **The root's cells.** Inputs that are modalities of one store ([`Parent`]) keep its cell
//! order, and the root gets its joint level: cell columns, embeddings and graphs, cut to the
//! kept cells by a plan of its own. Otherwise the root has the cell IDs alone, in the order of
//! the first modality and then the cells the others add; a `UserWarning` names the joint data of
//! a store that is not carried over.
//!
//! **The limit** (issue 2) holds for the whole call: the runs' needs add up, as memory freed by
//! one may stay with the process (issue 69). Each run gets the limit less what those before it
//! were priced at and the least that those after it need ([`Call::expect`]), so a limit that is
//! too small is refused before a modality is written (with `cells="shared"` it may take the runs
//! that find the cells to know).
//!
//! Does not: change the plans, or copy a modality that is not given. The docstring and the
//! public signature live in `python/cytoplex/_sink_modalities.py`.

use std::collections::{HashSet, VecDeque};
use std::ffi::CString;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cytoplex_core::{AtlasSchema, Axis, FloatDtype};
use cytoplex_error::CytoplexError;
use cytoplex_exec::{SinkMode, check_store_target, scan_source};
use cytoplex_plan::{CostEstimate, MemoryLimit, Output, Plan, RUN_OVERHEAD_BYTES, Returned, Sink};
use cytoplex_store::{
    AtlasSource, REORDER_BATCH_ENTRIES, StoreLayout, StoreWriter, TableAxis, Tiling,
    check_modality_names, modality_path, store_of_modality, write_reordered,
};
use polars::prelude::{Column, DataFrame, NamedFrom, Series};
use pyo3::exceptions::PyUserWarning;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use crate::atlas::{Atlas, open_source, wrong_type};
use crate::data_access::{RunArgs, cell_ids_staged};
use crate::errors::to_py_err;
use crate::materialize::{sink_returning, zarr};
use crate::run::{run_job, run_with};
use crate::stage::least_limit;
use crate::terminal;

const FUNCTION: &str = "sink_modalities";

/// Bytes [`write_reordered`] takes per entry of a batch, a batch denser than the mean included:
/// 16 for an entry read and put in order, and the rest for the writer.
const REORDER_ENTRY_BYTES: u64 = 40;

/// Write the atlases `modalities`, each with its name, as one new store at `path`.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (modalities, path, /, *, cells, layout, overwrite, memory_limit, threads, progress))]
#[allow(clippy::too_many_arguments)]
pub fn sink_modalities(
    py: Python<'_>,
    modalities: Vec<(String, Bound<'_, PyAny>)>,
    path: PathBuf,
    cells: &str,
    layout: &str,
    overwrite: bool,
    memory_limit: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let raise = |error: CytoplexError| to_py_err(py, &error);
    let layout = StoreLayout::parse(layout).map_err(raise)?;
    let shared = match cells {
        "shared" => true,
        "all" => false,
        _ => {
            return Err(raise(CytoplexError::InvalidParameter {
                parameter: "cells".to_owned(),
                value: format!("'{cells}'"),
                accepted: "'shared' (the cells in every modality) or 'all' (each modality's own)"
                    .to_owned(),
            }));
        }
    };
    let mut names = Vec::with_capacity(modalities.len());
    let mut plans = Vec::with_capacity(modalities.len());
    for (name, atlas) in &modalities {
        let Ok(atlas) = atlas.cast::<Atlas>() else {
            return Err(raise(wrong_type(
                &format!("{FUNCTION}({{'{name}': ...}})"),
                "an Atlas for each modality",
                atlas,
            )));
        };
        names.push(name.clone());
        plans.push(Arc::clone(atlas.get().plan()));
    }
    let thread_count = terminal::threads(py, FUNCTION, threads)?;
    terminal::check_progress(py, FUNCTION, progress)?;
    let limit = terminal::memory_limit(py, FUNCTION, memory_limit)?;
    check_inputs(&names, &plans, thread_count).map_err(raise)?;
    py.detach(|| check_store_target(&path, plans.iter().map(|plan| &**plan), overwrite))
        .map_err(raise)?;
    let (parent, left_out) = py.detach(|| Parent::of(&plans));

    let args = RunArgs {
        memory_limit: None,
        threads,
        progress,
    };
    let mut call = Call::new(py, FUNCTION, args, thread_count, limit);
    call.expect(&plans, parent.as_ref(), shared.then_some(None))?;
    let order = if shared {
        Some(call.shared_cells(&names, &mut plans, parent.as_ref())?)
    } else {
        None
    };
    if let Some(order) = &order {
        call.expect(&plans, parent.as_ref(), Some(Some(order)))?;
    }
    let tiling = plans[0].schema().tiling;
    let mut root = py
        .detach(|| create_root(layout, &path, tiling, overwrite))
        .map_err(raise)?;
    for (at, (name, plan)) in names.iter().zip(&plans).enumerate() {
        root = match &order {
            Some(order) if order.reordered[at] => {
                call.write_in_order(plan, root, name, &order.cells)?
            }
            _ => call.write(plan, root, name, &path)?,
        };
    }
    call.finish(root, &path, parent.as_ref(), order.map(|order| order.cells))?;
    warn_left_out(py, &left_out)
}

/// Check what can be checked of the inputs without reading anything.
fn check_inputs(
    names: &[String],
    plans: &[Arc<Plan>],
    threads: NonZeroUsize,
) -> Result<(), CytoplexError> {
    let refused = |value: String, problem: &str, accepted: &str| {
        terminal::invalid(FUNCTION, "modalities", value, problem, accepted)
    };
    check_modality_names(names)?;
    if names.len() < 2 {
        return Err(refused(
            format!("[{} modalities]", names.len()),
            "a store with modalities has two or more",
            "two or more atlases by name; write one alone with its sink_zarr",
        ));
    }
    for (at, plan) in plans.iter().enumerate() {
        plan.check_one_matrix()?;
        // A plan that ends in a sink is refused here (`CP-E216`).
        let sink = plan.sink(zarr(Path::new("atlas.cpx")))?;
        if let Some(error) = terminal::device_error(&Output::all(&sink), threads) {
            return Err(error);
        }
        if let Some(same) = plans[..at].iter().position(|other| other == plan) {
            return Err(refused(
                format!("'{}' and '{}'", names[same], names[at]),
                "they are the same atlas",
                "a different atlas for each modality",
            ));
        }
    }
    Ok(())
}

/// The writer of a new store with modalities, its joint level empty so far.
fn create_root(
    layout: StoreLayout,
    path: &Path,
    tiling: Tiling,
    overwrite: bool,
) -> Result<StoreWriter, CytoplexError> {
    let features = id_table(TableAxis::Features, Vec::new())?;
    StoreWriter::create_as(layout, path, &features, &[], tiling, overwrite)
}

/// A table of `axis` that holds only `ids`.
fn id_table(axis: TableAxis, ids: Vec<String>) -> Result<DataFrame, CytoplexError> {
    let ids = Column::from(Series::new(axis.id_column().into(), ids));
    DataFrame::new(ids.len(), vec![ids]).map_err(|error| CytoplexError::CorruptTable {
        path: axis.as_str().to_owned(),
        problem: error.to_string(),
    })
}

/// The one store that every input is a modality of.
struct Parent {
    source: AtlasSource,
    cells: Vec<String>,
}

impl Parent {
    /// The parent of `plans`, if they all have the same one and still read what it holds; and
    /// what of the joint levels of their stores is not carried over, for a warning.
    fn of(plans: &[Arc<Plan>]) -> (Option<Self>, Vec<String>) {
        // An aggregate's cells are groups: those of the store say nothing about them.
        let stores: Vec<Option<(PathBuf, AtlasSource)>> = (plans.iter())
            .map(|plan| {
                let (scan, changed) = plan.cells_scan();
                let store = store_of_modality(Path::new(scan.source()));
                store
                    .filter(|_| !changed.contains(&"aggregate"))
                    .map(|store| {
                        // Taken before the modalities are checked, so of the same version.
                        let source = AtlasSource::scan_store(&store);
                        let resolved = store.canonicalize().unwrap_or_else(|_| store.clone());
                        let modality = scan_source(scan);
                        let whole = source.and_then(|source| {
                            modality.check_schema(scan.schema())?;
                            Ok(source)
                        });
                        (
                            resolved,
                            whole.unwrap_or_else(|_| AtlasSource::new(store, None)),
                        )
                    })
            })
            .collect();
        let first = stores.first().and_then(Option::as_ref);
        let same = first.is_some_and(|(path, _)| {
            (stores.iter()).all(|store| store.as_ref().is_some_and(|(other, _)| other == path))
        });
        // One that was replaced has no stamp here (`AtlasSource::new`).
        let current = stores
            .iter()
            .flatten()
            .all(|(_, source)| source.scanned().is_some());
        if same
            && current
            && let Some((_, source)) = first
        {
            let cells = source
                .schema()
                .and_then(|schema| source.ids(TableAxis::Cells, schema.n_cells));
            if let Ok(cells) = cells {
                let source = source.clone();
                return (Some(Self { source, cells }), Vec::new());
            }
        }
        let mut seen = HashSet::new();
        let left_out = (stores.into_iter().flatten())
            .filter(|(path, _)| seen.insert(path.clone()))
            .filter_map(|(_, source)| {
                let path = source.path().display().to_string();
                if source.scanned().is_none() {
                    return Some(format!(
                        "whatever '{path}' held, which was replaced or deleted"
                    ));
                }
                let members = source.schema().map(|schema| joint_members(&schema));
                match members {
                    Ok(members) if members.is_empty() => None,
                    Ok(members) => Some(format!("{} of '{path}'", members.join(", "))),
                    Err(_) => Some(format!("whatever '{path}' holds, which cannot be read")),
                }
            })
            .collect();
        (None, left_out)
    }
}

/// What a joint level holds besides the cell IDs, by name.
fn joint_members(schema: &AtlasSchema) -> Vec<String> {
    let columns = (schema.cells.columns.iter())
        .filter(|column| column.name != TableAxis::Cells.id_column())
        .map(|column| format!("cell column '{}'", column.name));
    let embeddings = schema
        .embeddings
        .iter()
        .map(|entry| format!("embedding '{}'", entry.name));
    let graphs = schema
        .graphs
        .iter()
        .map(|entry| format!("graph '{}'", entry.name));
    let images = (schema.images.iter()).map(|entry| format!("image library '{}'", entry.name));
    columns
        .chain(embeddings)
        .chain(graphs)
        .chain(images)
        .collect()
}

/// The cells every modality keeps, in the new store's order.
#[derive(PartialEq)]
struct SharedCells {
    cells: Vec<String>,
    /// Of each modality, whether its plan gives them in another order.
    reordered: Vec<bool>,
}

/// The bytes that runs of `needs` take together after those that took `taken`.
fn total(taken: u64, needs: &VecDeque<u64>) -> u64 {
    let all = (needs.iter()).fold(taken, |sum, need| sum.saturating_add(*need));
    all.saturating_add(RUN_OVERHEAD_BYTES)
}

/// What the runs of one call share (`sink_modalities`, `sink_h5mu`).
pub(crate) struct Call<'a, 'py> {
    py: Python<'py>,
    /// The function called, for errors.
    function: &'static str,
    /// The threads and the progress callback of every run; the limit is `limit`.
    args: RunArgs<'a, 'py>,
    threads: NonZeroUsize,
    limit: Option<MemoryLimit>,
    /// What the runs so far were priced at.
    taken: u64,
    /// The least that each run still to come takes, with a limit.
    later: VecDeque<u64>,
}

impl<'a, 'py> Call<'a, 'py> {
    pub(crate) fn new(
        py: Python<'py>,
        function: &'static str,
        args: RunArgs<'a, 'py>,
        threads: NonZeroUsize,
        limit: Option<MemoryLimit>,
    ) -> Self {
        Self {
            py,
            function,
            args,
            threads,
            limit,
            taken: 0,
            later: VecDeque::new(),
        }
    }

    /// Note the least that each of the runs `sinks` takes, in their order, each beside the bytes
    /// given with it, and check that the limit holds them.
    ///
    /// # Errors
    /// `CP-E401` if it does not.
    pub(crate) fn expect_sinks(&mut self, sinks: &[(Arc<Plan>, u64)]) -> PyResult<()> {
        let Some(limit) = self.limit else {
            return Ok(());
        };
        let (threads, taken) = (self.threads, self.taken);
        let least = || {
            let needs = (sinks.iter())
                .map(|(sink, result)| {
                    least_limit(&Output::all(sink), *result, threads)
                        .map(CostEstimate::stage_memory)
                })
                .collect::<Result<VecDeque<u64>, CytoplexError>>()?;
            limit.check(total(taken, &needs)).map(|()| needs)
        };
        self.later = (self.py.detach(least)).map_err(|error| to_py_err(self.py, &error))?;
        Ok(())
    }

    /// The limit of the run that is next: less what those before and after it take.
    fn next_limit(&mut self) -> Option<MemoryLimit> {
        self.later.pop_front();
        let others = self
            .later
            .iter()
            .fold(self.taken, |sum, need| sum.saturating_add(*need));
        self.limit.map(|limit| limit.beside(others))
    }

    /// Note the least that every run from here on takes, in their order, and check that the
    /// limit holds them. `shared` is `None` for `cells="all"`, and the order for
    /// `cells="shared"` once the runs that find it are over.
    fn expect(
        &mut self,
        plans: &[Arc<Plan>],
        parent: Option<&Parent>,
        shared: Option<Option<&SharedCells>>,
    ) -> PyResult<()> {
        let Some(limit) = self.limit else {
            return Ok(());
        };
        let raise = |error: CytoplexError| to_py_err(self.py, &error);
        let joint = match parent {
            Some(parent) => {
                // Cut to all cells but one: priced as the largest cut there can be.
                let plan = open_source(self.py, &parent.source)?;
                Some(match parent.cells.get(1..) {
                    Some(cells) if !cells.is_empty() => {
                        plan.take_cells(cells.iter().cloned()).map_err(raise)?
                    }
                    _ => plan,
                })
            }
            None => None,
        };
        let (threads, taken) = (self.threads, self.taken);
        let least = |plan: &Arc<Plan>| {
            let sink = plan.sink(zarr(Path::new("atlas.cpx")))?;
            least_limit(&Output::all(&sink), 0, threads).map(CostEstimate::stage_memory)
        };
        let needs = || {
            let mut needs = VecDeque::new();
            if shared == Some(None) {
                for plan in plans {
                    needs.push_back(least_for_cell_ids(plan, threads)?);
                }
            }
            for (at, plan) in plans.iter().enumerate() {
                needs.push_back(least(plan)?);
                if let Some(Some(order)) = shared
                    && order.reordered[at]
                {
                    needs.push_back(reorder_needs(plan, &order.cells).least());
                }
            }
            if let Some(joint) = &joint {
                needs.push_back(least(joint)?);
            }
            limit.check(total(taken, &needs))?;
            if shared == Some(None) {
                // The fewer cells are kept, the denser their rows are priced at, by the same
                // bound on the entries: leave the runs that write them some room for it.
                let roomy: VecDeque<u64> = (needs.iter().enumerate())
                    .map(|(at, need)| need + if at < plans.len() { 0 } else { need / 4 })
                    .collect();
                if limit.check(total(taken, &roomy)).is_ok() {
                    return Ok(roomy);
                }
            }
            Ok(needs)
        };
        self.later = self.py.detach(needs).map_err(raise)?;
        Ok(())
    }

    /// Cut `plans` to the cells that all of them keep.
    fn shared_cells(
        &mut self,
        names: &[String],
        plans: &mut [Arc<Plan>],
        parent: Option<&Parent>,
    ) -> PyResult<SharedCells> {
        let mut kept: Vec<Vec<String>> = Vec::with_capacity(plans.len());
        for plan in plans.iter() {
            let limit = self.next_limit().into();
            let (ids, memory) = cell_ids_staged(self.py, FUNCTION, plan, self.args, limit)?;
            self.taken = self.taken.saturating_add(memory);
            kept.push(ids);
        }
        let sets: Vec<HashSet<&str>> = (kept.iter())
            .map(|ids| ids.iter().map(String::as_str).collect())
            .collect();
        let in_all = |id: &&String| sets.iter().all(|set| set.contains(id.as_str()));
        let order = parent.map_or(&kept[0], |parent| &parent.cells);
        let cells: Vec<String> = order.iter().filter(in_all).cloned().collect();
        if cells.is_empty() {
            let held: Vec<String> = (names.iter().zip(&kept))
                .map(|(name, ids)| match ids.first() {
                    Some(first) => format!("'{name}' has {} such as '{first}'", ids.len()),
                    None => format!("'{name}' has none"),
                })
                .collect();
            let error = terminal::invalid(
                FUNCTION,
                "cells",
                "'shared'".to_owned(),
                &format!("no cell is in every modality ({})", held.join(", ")),
                "atlases that name the same cells alike, or cells='all'",
            );
            return Err(to_py_err(self.py, &error));
        }
        let mut reordered = Vec::with_capacity(plans.len());
        for (plan, ids) in plans.iter_mut().zip(&kept) {
            reordered.push(!ids.iter().filter(in_all).eq(&cells));
            if ids.len() != cells.len() {
                *plan = plan
                    .take_cells(cells.iter().cloned())
                    .map_err(|error| to_py_err(self.py, &error))?;
            }
        }
        Ok(SharedCells { cells, reordered })
    }

    /// Run `plan` into the modality `name` of `root`, the store that will be at `path`.
    fn write(
        &mut self,
        plan: &Arc<Plan>,
        mut root: StoreWriter,
        name: &str,
        path: &Path,
    ) -> PyResult<StoreWriter> {
        let run = self.prepare(plan, zarr(&modality_path(path, name)), 0)?;
        let name = name.to_owned();
        run_with(
            self.py,
            &run.physical,
            run.threads,
            self.args.progress,
            move |pipeline, options| {
                pipeline.sink_modality(options, &mut root, &name)?;
                Ok(root)
            },
        )
    }

    /// [`Call::write`] with the cells in the order of `cells`, through a temporary store.
    fn write_in_order(
        &mut self,
        plan: &Arc<Plan>,
        mut root: StoreWriter,
        name: &str,
        cells: &[String],
    ) -> PyResult<StoreWriter> {
        let folder = tempfile::Builder::new()
            .prefix("cytoplex-modalities-")
            .tempdir()
            .map_err(|error| {
                let error = CytoplexError::StoreIo {
                    operation: format!("create a temporary folder for {FUNCTION}()"),
                    path: std::env::temp_dir().display().to_string(),
                    detail: error.to_string(),
                };
                to_py_err(self.py, &error)
            })?;
        let store = folder.path().join("atlas.cpx");
        let limit = self.next_limit();
        let memory = sink_returning(
            self.py,
            FUNCTION,
            plan,
            zarr(&store),
            SinkMode::joint_only(),
            limit,
            self.args.threads,
            self.args.progress,
            0,
        )?;
        self.taken = self.taken.saturating_add(memory);
        let (batch, memory) = reorder_needs(plan, cells)
            .within(self.next_limit())
            .map_err(|error| to_py_err(self.py, &error))?;
        self.taken = self.taken.saturating_add(memory);
        let (name, cells, threads) = (name.to_owned(), cells.to_vec(), self.threads);
        run_job(self.py, self.threads, self.args.progress, move |options| {
            let pool = thread_pool(threads)?;
            pool.install(|| {
                let source = AtlasSource::scan_store(&store)?;
                let check = || options.control.check();
                write_reordered(&source, &cells, &mut root, &name, batch, &check)?;
                Ok(root)
            })
        })
    }

    /// Finish `root`, whose modalities are written: with the joint level of `parent` cut to the
    /// kept cells, or with the cell IDs alone. `shared` is the cell order, if there is one.
    fn finish(
        &mut self,
        root: StoreWriter,
        path: &Path,
        parent: Option<&Parent>,
        shared: Option<Vec<String>>,
    ) -> PyResult<()> {
        let raise = |error: CytoplexError| to_py_err(self.py, &error);
        let cells = match shared {
            Some(cells) => cells,
            None => self.py.detach(|| root.joint_cell_ids()).map_err(raise)?,
        };
        let Some(parent) = parent else {
            let threads = self.threads;
            return run_job(self.py, threads, self.args.progress, move |options| {
                let cells = id_table(TableAxis::Cells, cells)?;
                thread_pool(threads)?
                    .install(|| root.finish_checked(&cells, None, &|| options.control.check()))
            });
        };
        let mut plan = open_source(self.py, &parent.source)?;
        if cells.len() != parent.cells.len() {
            plan = plan.take_cells(cells).map_err(raise)?;
        }
        let run = self.prepare(&plan, zarr(path), 0)?;
        run_with(
            self.py,
            &run.physical,
            run.threads,
            self.args.progress,
            move |pipeline, options| pipeline.sink_joint_level(options, root),
        )
        .map(|_| ())
    }

    /// The run of `plan` into `target` beside `result` bytes, within what is left of the limit.
    pub(crate) fn prepare(
        &mut self,
        plan: &Arc<Plan>,
        target: Sink,
        result: u64,
    ) -> PyResult<terminal::RunArguments> {
        let sink = (plan.sink(target)).map_err(|error| to_py_err(self.py, &error))?;
        let RunArgs {
            threads, progress, ..
        } = self.args;
        let limit = self.next_limit();
        let run = terminal::run_arguments(
            self.py,
            self.function,
            &sink,
            limit,
            threads,
            progress,
            result,
        )?;
        self.taken = self.taken.saturating_add(run.stage_memory());
        Ok(run)
    }
}

/// The least that finding the cells of `plan` takes beside the other runs of the call.
fn least_for_cell_ids(plan: &Arc<Plan>, threads: NonZeroUsize) -> Result<u64, CytoplexError> {
    let result = Returned::Columns(Axis::Cells, 0).memory(plan);
    if plan.cell_axis_changed_by().is_none() && plan.root().is_stored() {
        return Ok(result);
    }
    let output = Output::members(plan, Vec::new())?;
    least_limit(&output, result, threads).map(CostEstimate::stage_memory)
}

/// What [`write_reordered`] takes for one modality.
struct ReorderNeeds {
    /// The bytes held whatever the batch: the order as text and positions, the cell table, the
    /// embeddings and the graphs.
    fixed: u64,
    /// The entries of the modality.
    entries: u64,
    /// The entries of one cell block, the smallest batch, at the mean of its rows.
    block: u64,
}

/// What putting the cells `ids` of a store with the output of `plan` in order takes.
fn reorder_needs(plan: &Plan, ids: &[String]) -> ReorderNeeds {
    let schema = plan.schema();
    let width = |dtype: FloatDtype| match dtype {
        FloatDtype::Float32 => 4,
        FloatDtype::Float64 => 8,
    };
    let rows = ids.len() as u64;
    // As read and as reordered; a graph also has the place of each edge.
    let embeddings = (schema.embeddings.iter()).map(|entry| {
        let rows = match entry.axis {
            Axis::Cells => rows,
            Axis::Features => schema.n_features,
        };
        rows.saturating_mul(entry.width)
            .saturating_mul(2 * width(entry.dtype))
    });
    let graphs = (schema.graphs.iter()).map(|entry| {
        let edges = (entry.nnz).saturating_mul(2 * (4 + width(entry.dtype)) + 8);
        edges.saturating_add(rows.saturating_mul(20))
    });
    let members = embeddings.chain(graphs).fold(0, u64::saturating_add);
    let table = Returned::Table(Axis::Cells).memory(plan);
    let entries: u64 = schema.layers.iter().map(|layer| layer.nnz).sum();
    let block = u128::from(entries) * u128::from(schema.tiling.cell_block_size)
        / u128::from(schema.n_cells.max(1));
    ReorderNeeds {
        fixed: (ids.iter().map(|id| id.len() as u64 + 24).sum::<u64>() * 4)
            .saturating_add(members)
            .saturating_add(table),
        entries,
        block: u64::try_from(block).unwrap_or(u64::MAX).min(entries),
    }
}

impl ReorderNeeds {
    /// The bytes with a batch of `entries`, beside the other runs of the call.
    fn memory(&self, entries: u64) -> u64 {
        (self.fixed).saturating_add(entries.saturating_mul(REORDER_ENTRY_BYTES))
    }

    /// The bytes with the smallest batch.
    fn least(&self) -> u64 {
        self.memory(self.block)
    }

    /// The batch that fits `limit`, and the bytes it takes.
    ///
    /// # Errors
    /// `CP-E401` if the smallest does not fit.
    fn within(&self, limit: Option<MemoryLimit>) -> Result<(u64, u64), CytoplexError> {
        let mut batch = REORDER_BATCH_ENTRIES.min(self.entries);
        if let Some(limit) = limit {
            limit.check(self.least().saturating_add(RUN_OVERHEAD_BYTES))?;
            let free = limit.bytes() - RUN_OVERHEAD_BYTES - self.fixed;
            batch = batch.min(free / REORDER_ENTRY_BYTES);
        }
        let batch = batch.max(self.block);
        Ok((batch, self.memory(batch)))
    }
}

/// A pool of `threads` threads for the part of a call that is no plan's run (R7).
fn thread_pool(threads: NonZeroUsize) -> Result<rayon::ThreadPool, CytoplexError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.get())
        .thread_name(|index| format!("cytoplex-modalities-{index}"))
        .build()
        .map_err(|error| CytoplexError::ThreadStart {
            threads: threads.get() as u64,
            problem: error.to_string(),
        })
}

/// Raise one `UserWarning` that names the joint data left out, if any was.
fn warn_left_out(py: Python<'_>, left_out: &[String]) -> PyResult<()> {
    if left_out.is_empty() {
        return Ok(());
    }
    let message = format!(
        "the new store has no joint data, as its modalities do not all come from one store: \
         {} is not in it; join the columns you need to a modality with join_cells first",
        left_out.join("; ")
    );
    let message = CString::new(message.replace('\0', " ")).unwrap_or_default();
    // Two levels: the caller of the Python function `sink_modalities`.
    PyErr::warn(py, &py.get_type::<PyUserWarning>(), &message, 2)
}
