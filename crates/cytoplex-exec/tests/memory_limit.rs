//! Task 5.5 and issue #2 Done when: a run adds no more to the process's memory than the
//! limit it was accepted under, whatever the sink; impossible plans raise `CP-E401`
//! before running.
//!
//! What is measured is what a limit means (`cytoplex_plan`'s `memory_limit.rs`): the peak
//! resident memory of a fresh process minus its resident memory when the run starts.
//! Each [`Case`] runs in a child process (this binary, running only
//! [`child_runs_the_plan_within_the_limit`]), so writing the store and the unlimited
//! reference run do not count: on macOS the parent runs it under `/usr/bin/time -l`
//! (its maximum resident set size), on Linux the child reads `VmHWM` from
//! `/proc/self/status`; Windows has neither and skips the checks. A busy machine does not
//! raise that peak: it depends on what the process itself touched. The child also reports
//! its peak heap bytes (`peak_alloc`) and the model's number; `cargo test -- --nocapture`
//! prints them.
//!
//! The stores: [`N_FEATURES`] features of seeded `uint32` counts (about 20% of features per
//! cell) at the writer's default tiling (4096 x 1024); the skewed one's first tenth of
//! cells holds four times as many, so its first blocks are far above the mean density. The
//! plan is `normalize_total(1e4)` then `log1p` on 4 threads: streamed and dropped, or
//! written to a store or an `.h5ad` file. Every case's limit is below what the plan takes
//! unlimited. What a limited run gives is the unlimited run's, bit for bit (R11): the
//! streamed rows, the files of the store.
//!
//! `CP-E401`: on a store whose matrix arrays are deleted (any read fails), a limit below
//! the plan's smallest peak gives `CP-E401` with that peak, and that peak is exactly
//! the smallest limit that fits (64 cells a block, one block in flight).

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cytoplex_core::{FeatureIds, Tiling};
use cytoplex_exec::{CellValues, ExecuteOptions, Pipeline};
use cytoplex_plan::{
    Blocks, Member, MemoryLimit, Operation, OptimizeOptions, OptimizedPlan, Output,
    PhysicalOptions, PhysicalPlan, Plan, Sink, optimize,
};
use cytoplex_store::{
    AtlasSource, CellBlock, LayerSpec, LayerWriteOptions, StoreWriter, TableAxis, TileGrid,
    ValueDtype, open_atlas_schema, read_ids,
};
use peak_alloc::PeakAlloc;
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};

#[global_allocator]
static ALLOCATOR: PeakAlloc = PeakAlloc;

const N_FEATURES: usize = 2_000;
/// Cells written per `StoreWriter::push`.
const WRITE_CELLS: usize = 4_096;
const THREADS: usize = 4;
/// Where the parent tells the child its store is, what to do with it and the limit.
const CHILD_STORE: &str = "CYTOPLEX_TEST_MEMORY_LIMIT_STORE";
const CHILD_END: &str = "CYTOPLEX_TEST_MEMORY_LIMIT_END";
const CHILD_LIMIT: &str = "CYTOPLEX_TEST_MEMORY_LIMIT_BYTES";
/// The line the child prints its results on.
const REPORT: &str = "cytoplex-memory-limit:";

/// A small deterministic generator (memory/test_seed_isolation.md).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
}

/// Write the counts as a store at `target` (features 1 to 9 apart: mean density 20%; in the
/// first `n_dense` cells 1 or 2 apart, three times as many).
/// Returns the dataset's bytes as CSR in memory.
fn write_store(target: &Path, n_cells: usize, n_dense: usize) -> u64 {
    let feature_ids: Vec<String> = (0..N_FEATURES)
        .map(|feature| format!("G{feature}"))
        .collect();
    let cell_ids: Vec<String> = (0..n_cells).map(|cell| format!("c{cell}")).collect();
    let features = DataFrame::new(
        N_FEATURES,
        vec![Series::new("feature_id".into(), feature_ids).into_column()],
    )
    .unwrap();
    let cells = DataFrame::new(
        n_cells,
        vec![Series::new("cell_id".into(), cell_ids).into_column()],
    )
    .unwrap();
    let specs = [LayerSpec {
        name: "counts".to_owned(),
        dtype: ValueDtype::U32,
        options: LayerWriteOptions::default(),
    }];
    let mut writer =
        StoreWriter::create(target, &features, &specs, Tiling::default(), false).unwrap();
    let mut random = Lcg(11);
    let mut nnz = 0_u64;
    for first in (0..n_cells).step_by(WRITE_CELLS) {
        let mut indptr = vec![0_u64];
        let (mut indices, mut data) = (Vec::new(), Vec::new());
        for cell in first..(first + WRITE_CELLS).min(n_cells) {
            let gap = if cell < n_dense { 2 } else { 9 };
            let mut feature = random.next() % gap;
            while feature < N_FEATURES as u64 {
                let draw = random.next();
                indices.push(feature as u32);
                data.push(1 + (draw % 50) as u32);
                feature += 1 + draw / 50 % gap;
            }
            indptr.push(indices.len() as u64);
        }
        nnz += indices.len() as u64;
        let block = CellBlock::from_u32(indptr, indices, data, N_FEATURES as u64).unwrap();
        writer.push(&[block]).unwrap();
    }
    writer.finish(&cells, None).unwrap();
    nnz * 8 + (n_cells as u64 + 1) * 8
}

fn scan(store: &Path) -> Arc<Plan> {
    let schema = open_atlas_schema(store).unwrap();
    let feature_ids =
        FeatureIds::new(read_ids(store, TableAxis::Features, schema.n_features).unwrap());
    Plan::scan(store.display().to_string(), schema, feature_ids)
}

/// Where a run's blocks go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    /// To this test, which hashes and drops them.
    Stream,
    /// To a new store.
    Zarr,
    /// To a new `.h5ad` file.
    H5ad,
}

impl End {
    const ALL: [Self; 3] = [Self::Stream, Self::Zarr, Self::H5ad];

    fn name(self) -> &'static str {
        match self {
            Self::Stream => "stream",
            Self::Zarr => "zarr",
            Self::H5ad => "h5ad",
        }
    }

    /// Where a sink writes, beside the store.
    fn target(self, store: &Path, run: &str) -> PathBuf {
        store.with_extension(format!("{run}.{}", self.name()))
    }
}

/// `normalize_total(1e4)` then `log1p`, reading `log1p` or written to `target` (all
/// optimizer rules).
fn plan(store: &Path, end: End, target: &Path) -> OptimizedPlan {
    let plan = scan(store)
        .normalize_total(Some(1e4), Some("counts"), "norm")
        .unwrap()
        .log1p(Some("norm"), "log1p")
        .unwrap();
    let path = target.display().to_string();
    let output = match end {
        End::Stream => Output::members(&plan, [Member::Layer("log1p".to_owned())]).unwrap(),
        End::Zarr => Output::all(&plan.sink(Sink::Zarr { path }).unwrap()),
        End::H5ad => Output::all(&plan.sink(Sink::H5ad { path }).unwrap()),
    };
    optimize(&[output], OptimizeOptions::default())
}

fn limit(bytes: u64) -> MemoryLimit {
    MemoryLimit::new(NonZeroU64::new(bytes).unwrap())
}

/// The options of a run under a limit: the store's densest cell block, as the Python
/// methods give it.
fn limited_options(store: &Path) -> PhysicalOptions {
    let schema = open_atlas_schema(store).unwrap();
    let grid = TileGrid::new(schema.n_cells, schema.n_features, schema.tiling).unwrap();
    let source = AtlasSource::new(store, None);
    PhysicalOptions {
        densest_block_percent: source.densest_block_percent("counts", grid).unwrap(),
        ..PhysicalOptions::for_threads(NonZeroUsize::new(THREADS).unwrap())
    }
}

/// The streamed plan fitted to `bytes`.
fn fitted(store: &Path, bytes: u64) -> Result<PhysicalPlan, cytoplex_error::CytoplexError> {
    PhysicalPlan::within_memory_limit(
        plan(store, End::Stream, store),
        limited_options(store),
        limit(bytes),
        0,
    )
}

/// What a run streamed: blocks, rows and a hash of every row's features and value bits.
#[derive(Debug, PartialEq, Eq)]
struct Streamed {
    blocks: u64,
    rows: u64,
    hash: u64,
}

/// Run `plan`, consuming each block (hashing its rows) and recycling it.
fn run(plan: &PhysicalPlan) -> Streamed {
    let pipeline = Pipeline::new(plan, 0).unwrap();
    let options = ExecuteOptions::new(NonZeroUsize::new(THREADS).unwrap());
    let mut stream = pipeline.run(options).unwrap();
    let mut streamed = Streamed {
        blocks: 0,
        rows: 0,
        hash: 0xcbf2_9ce4_8422_2325,
    };
    let mut mix = |value: u64| {
        streamed.hash = (streamed.hash ^ value).wrapping_mul(0x0100_0000_01b3);
    };
    let (mut blocks, mut rows) = (0, 0);
    while let Some(block) = stream.next() {
        let block = block.unwrap();
        let layer = &block.layers["log1p"];
        let CellValues::F32(values) = layer.data() else {
            panic!("log1p is not float32")
        };
        for (&cell, row) in block.cells.iter().zip(layer.indptr().windows(2)) {
            mix(cell);
            let range = row[0] as usize..row[1] as usize;
            for (&feature, value) in layer.indices()[range.clone()].iter().zip(&values[range]) {
                mix(u64::from(feature) << 32 | u64::from(value.to_bits()));
            }
        }
        blocks += 1;
        rows += block.cells.len() as u64;
        stream.recycle(block);
    }
    streamed.blocks = blocks;
    streamed.rows = rows;
    streamed
}

/// Run `plan` to its end: its sink if it has one, else [`run`].
fn finish(plan: &PhysicalPlan) -> Streamed {
    let is_sink = matches!(
        plan.optimized().nodes().last().unwrap().operation(),
        Operation::Node(node) if matches!(node.as_ref(), Plan::Sink(_))
    );
    if !is_sink {
        return run(plan);
    }
    Pipeline::new(plan, 0)
        .unwrap()
        .sink(
            ExecuteOptions::new(NonZeroUsize::new(THREADS).unwrap()),
            false,
        )
        .unwrap();
    Streamed {
        blocks: 0,
        rows: 0,
        hash: 0,
    }
}

/// The scan's cells per block and the blocks in flight of `plan`.
fn blocks_of(plan: &PhysicalPlan) -> (u64, u64) {
    let Blocks::Cells(cells) = plan.executions()[0].blocks() else {
        panic!("the scan streams")
    };
    (cells, plan.options().blocks_in_flight.get())
}

/// The resident memory of this process, in bytes.
fn resident_bytes() -> u64 {
    let pid = sysinfo::get_current_pid().unwrap();
    let mut system = sysinfo::System::new();
    system.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::Some(&[pid]),
        false,
        sysinfo::ProcessRefreshKind::nothing().with_memory(),
    );
    system.process(pid).unwrap().memory()
}

/// The child: run the fitted plan on the parent's store and report.
#[test]
#[ignore = "run by the tests below in a child process"]
fn child_runs_the_plan_within_the_limit() {
    let Ok(store) = std::env::var(CHILD_STORE) else {
        return;
    };
    let store = Path::new(&store);
    let end = std::env::var(CHILD_END).unwrap();
    let end = End::ALL
        .into_iter()
        .find(|known| known.name() == end)
        .unwrap();
    let bytes = std::env::var(CHILD_LIMIT).unwrap().parse().unwrap();
    // A run on a tiny store first: the code of this binary that a run touches is then in
    // memory. Built without optimization it is 500 MB, and its pages would count as the
    // run's (the Python tests measure the released code from a cold start).
    let tiny = store.with_extension(format!("tiny.{}", end.name()));
    write_store(&tiny, 64, 0);
    finish(&PhysicalPlan::new(
        plan(&tiny, end, &end.target(&tiny, "warm")),
        limited_options(&tiny),
    ));
    let start = resident_bytes();
    ALLOCATOR.reset_peak_usage();
    let before = ALLOCATOR.current_usage();
    let plan = PhysicalPlan::within_memory_limit(
        plan(store, end, &end.target(store, "limited")),
        limited_options(store),
        limit(bytes),
        0,
    )
    .unwrap();
    let streamed = finish(&plan);
    let peak_heap = ALLOCATOR.peak_usage() - before;
    let (cells, in_flight) = blocks_of(&plan);
    println!(
        "{REPORT} blocks={} rows={} hash={} block_cells={cells} in_flight={in_flight} estimate={} heap_estimate={} peak_heap={peak_heap} start={start} vm_hwm={}",
        streamed.blocks,
        streamed.rows,
        streamed.hash,
        plan.estimate().process_memory(),
        plan.estimate().peak_memory(),
        linux_peak_rss().unwrap_or(0),
    );
}

/// `VmHWM` (peak resident set) of this process in bytes, on Linux.
fn linux_peak_rss() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// The `key=value` of the child's report line.
fn field(report: &str, key: &str) -> u64 {
    report
        .split_whitespace()
        .find_map(|item| item.strip_prefix(&format!("{key}=")))
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| panic!("no {key} in {report}"))
}

#[test]
fn impossible_limits_raise_cp_e401_before_reading() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("small.cpx");
    write_store(&store, 5_000, 0);
    // Without the chunks of its matrix arrays, any read of the layer's cells fails; where
    // its tiles start (`tile_offsets`) is all that fitting a plan reads.
    for array in ["indices", "data", "indptr"] {
        std::fs::remove_dir_all(store.join("layers/counts").join(array).join("c")).unwrap();
    }
    let error = fitted(&store, 100_000).unwrap_err();
    assert_eq!(error.code(), "CP-E401");
    let cytoplex_error::CytoplexError::MemoryLimit {
        required_bytes,
        limit_bytes,
    } = error
    else {
        panic!("{error}")
    };
    assert_eq!(limit_bytes, 100_000);
    assert!(required_bytes > limit_bytes);
    let message = error.to_string();
    assert!(
        message.contains(&format!(
            "the plan needs at least {required_bytes} bytes but memory_limit is {limit_bytes} bytes"
        )),
        "{message}"
    );
    // The smallest peak is a limit that fits, with the smallest blocks; one byte less
    // does not.
    let smallest = fitted(&store, required_bytes).unwrap();
    assert_eq!(smallest.estimate().process_memory(), required_bytes);
    assert_eq!(blocks_of(&smallest), (64, 1));
    let error = fitted(&store, required_bytes - 1).unwrap_err();
    assert_eq!(error.code(), "CP-E401");
    assert!(
        error
            .to_string()
            .contains(&format!("at least {required_bytes} bytes"))
    );
    // Running reads the store, and fails.
    let pipeline = Pipeline::new(&smallest, 0).unwrap();
    let options = ExecuteOptions::new(NonZeroUsize::new(1).unwrap());
    let mut stream = pipeline.run(options).unwrap();
    assert!(stream.next().unwrap().is_err());
}

/// The child's report and what its run added to its resident memory, for `end` of the
/// plan on `store` under `bytes`.
fn run_child(store: &Path, end: End, bytes: u64) -> (String, u64) {
    let test = std::env::current_exe().unwrap();
    let mut command = if cfg!(target_os = "macos") {
        let mut command = std::process::Command::new("/usr/bin/time");
        command.arg("-l").arg(&test);
        command
    } else {
        std::process::Command::new(&test)
    };
    let child = command
        .args([
            "child_runs_the_plan_within_the_limit",
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_STORE, store)
        .env(CHILD_END, end.name())
        .env(CHILD_LIMIT, bytes.to_string())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&child.stdout);
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "child failed:\n{stdout}\n{stderr}");
    let report = stdout
        .lines()
        .find_map(|line| line.split_once(REPORT).map(|(_, rest)| rest.to_owned()))
        .unwrap_or_else(|| panic!("no report from the child:\n{stdout}\n{stderr}"));
    let peak = if cfg!(target_os = "macos") {
        // `/usr/bin/time -l`: "  123456  maximum resident set size" (bytes).
        stderr
            .lines()
            .find(|line| line.contains("maximum resident set size"))
            .and_then(|line| line.split_whitespace().next()?.parse().ok())
            .unwrap_or_else(|| panic!("no maximum resident set size:\n{stderr}"))
    } else {
        field(&report, "vm_hwm")
    };
    let start = field(&report, "start");
    assert!(start > 0 && peak > start, "peak {peak}, start {start}");
    (report, peak - start)
}

/// Whether this system tells a process's peak resident memory to this test.
fn peak_is_known() -> bool {
    let known = cfg!(any(target_os = "linux", target_os = "macos"));
    if !known {
        eprintln!("peak RSS is read on Linux and macOS only; skipped");
    }
    known
}

/// Run `end` of the plan on `store` under `bytes` in a fresh process: it adds at most
/// that, and less than the plan would take unlimited. Returns the child's report.
fn check(store: &Path, end: End, bytes: u64) -> String {
    let unlimited = PhysicalPlan::new(
        plan(store, end, &end.target(store, "unlimited")),
        PhysicalOptions::for_threads(NonZeroUsize::new(THREADS).unwrap()),
    )
    .estimate();
    assert!(
        unlimited.peak_memory() > bytes / 2,
        "the limit does not bind"
    );
    let (report, added) = run_child(store, end, bytes);
    println!(
        "{}: limit {bytes} B, added {added} B; child:{report}",
        end.name()
    );
    assert!(field(&report, "estimate") <= bytes);
    assert!(
        added <= bytes,
        "a {} run added {added} B under a limit of {bytes} B: {report}",
        end.name()
    );
    report
}

/// Every file under `root`, but the provenance (it records when the run was).
fn files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut found = BTreeMap::new();
    let mut folders = vec![root.to_owned()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if path.file_name().unwrap() != "provenance.json" {
                let name = path.strip_prefix(root).unwrap().to_owned();
                found.insert(name, std::fs::read(&path).unwrap());
            }
        }
    }
    found
}

#[test]
fn every_end_of_a_run_stays_within_its_limit() {
    if !peak_is_known() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("large.cpx");
    let small = 64 << 20;
    // HDF5 holds some 20 MB of its own.
    let for_h5ad = 100_000_000;
    // The store writer needs a whole cell block and a shard, whatever the blocks.
    let for_store = 220_000_000;
    let dataset = write_store(&store, 84_000, 0);
    assert!(dataset >= 4 * small, "dataset {dataset} B");

    let threads = PhysicalOptions::for_threads(NonZeroUsize::new(THREADS).unwrap());
    let expected = run(&PhysicalPlan::new(
        plan(&store, End::Stream, &store),
        threads,
    ));
    let report = check(&store, End::Stream, small);
    assert_eq!(field(&report, "rows"), expected.rows);
    assert_eq!(field(&report, "hash"), expected.hash, "limited rows differ");
    // The limit binds: blocks as small as the unlimited run's, and fewer at once.
    assert!(field(&report, "blocks") >= expected.blocks);
    assert!(field(&report, "in_flight") < THREADS as u64);
    assert!(field(&report, "block_cells") < Tiling::default().cell_block_size);

    check(&store, End::H5ad, for_h5ad);

    let target = End::Zarr.target(&store, "unlimited");
    finish(&PhysicalPlan::new(
        plan(&store, End::Zarr, &target),
        threads,
    ));
    check(&store, End::Zarr, for_store);
    let (expected, limited) = (files(&target), files(&End::Zarr.target(&store, "limited")));
    assert!(expected.len() > 50, "{} files", expected.len());
    assert!(expected == limited, "the limited run's store differs");
}

#[test]
fn a_skewed_store_stays_within_its_limit() {
    if !peak_is_known() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("skewed.cpx");
    write_store(&store, 60_000, 8_192);
    let densest = limited_options(&store).densest_block_percent;
    assert!(densest > 200, "densest block {densest}%");
    for end in [End::Stream, End::H5ad] {
        check(&store, end, 100_000_000);
    }
}
