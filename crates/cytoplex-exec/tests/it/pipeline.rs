//! Task 5.2: the pipeline executor on a store written for the test.
//!
//! The store has 1000 cells x 300 features of seeded `uint32` counts (an all-zero cell
//! included) in 64 x 128 tiles, so 16 cell blocks of 3 tiles each. Checked: the stream
//! of `normalize_total(1e4)` then `log1p` equals the same maps computed by hand, in cell
//! order, bit for bit, on 1 to 8 threads and 1 to 5 blocks in flight (R11); the fused
//! pass (every optimizer rule) equals the maps run one by one (no rule), bit for bit
//! (task 4.4 Open (1) and (2) for these nodes); nodes the executor does not run yet give
//! `CP-E601` before anything is read; a slow consumer stops the reading (backpressure);
//! dropping the stream early stops the producer. Task 9.1: `on(device="auto")` on a
//! machine without a GPU runs on the CPU with the same bits, and a GPU asked for by name
//! is refused (`CP-E504` not found) before anything is read; task 9.2: a GPU found by a
//! build without its runtime is refused with `CP-E505` (the GPU runs are in
//! `gpu_kernels.rs`). Task 9.6: a chain alternating devices (GPU maps, a CPU cell
//! filter on their output, a GPU `normalize_total` on the filter's output) runs: on
//! `auto` without a GPU with the CPU's bits, and on each GPU found (`--features wgpu`
//! or `cuda`; `SKIPPED` otherwise) within 1e-6 relative of the CPU.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use cytoplex_core::{BinaryOp, CellExpr, Expr, FeatureIds, Literal, QcMetric, Tiling};
use cytoplex_exec::{
    CellGraph, CellValues, ExecuteOptions, NodeStatistics, Pipeline, PipelineBlock, cluster,
    connectivities, nearest_neighbors, umap_layout,
};
use cytoplex_plan::{
    Cluster, ClusterMethod, DeviceRequest, Devices, Member, Metric, NeighborSearch, Neighbors,
    Operation, OptimizeOptions, Output, PhysicalOptions, PhysicalPlan, Plan, Umap, WgpuBackend,
    physical_plan,
};
use cytoplex_store::{
    CellBlock, LayerSpec, LayerWriteOptions, StoreWriter, TableAxis, ValueDtype, open_atlas_schema,
    read_ids,
};
use polars::prelude::{DataFrame, DataType, IntoColumn, NamedFrom, Series};
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::{MaybeBytesIterator, ReadableStorageTraits, StorageError, StoreKey};

const N_CELLS: usize = 1000;
const N_FEATURES: usize = 300;
const ZERO_CELL: usize = 5;
const TILING: Tiling = Tiling {
    cell_block_size: 64,
    feature_block_size: 128,
};
const TARGET_SUM: f64 = 1e4;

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

/// The counts, one sparse row per cell: (feature, count) with increasing features.
fn counts() -> Vec<Vec<(u32, u32)>> {
    let mut random = Lcg(7);
    (0..N_CELLS)
        .map(|cell| {
            (0..N_FEATURES as u32)
                .filter_map(|feature| {
                    let draw = random.next();
                    (cell != ZERO_CELL && draw.is_multiple_of(10))
                        .then_some((feature, 1 + (draw / 10 % 40) as u32))
                })
                .collect()
        })
        .collect()
}

/// Write the counts as a store at `target`.
fn write_store(target: &Path) {
    write_store_with(target, LayerWriteOptions::default());
}

/// [`write_store`] with the layer written by `options`.
fn write_store_with(target: &Path, options: LayerWriteOptions) {
    let rows = counts();
    let feature_ids: Vec<String> = (0..N_FEATURES)
        .map(|feature| format!("G{feature}"))
        .collect();
    let cell_ids: Vec<String> = (0..N_CELLS).map(|cell| format!("c{cell}")).collect();
    let features = DataFrame::new(
        N_FEATURES,
        vec![Series::new("feature_id".into(), feature_ids).into_column()],
    )
    .unwrap();
    let cells = DataFrame::new(
        N_CELLS,
        vec![Series::new("cell_id".into(), cell_ids).into_column()],
    )
    .unwrap();
    let specs = [LayerSpec {
        name: "counts".to_owned(),
        dtype: ValueDtype::U32,
        options,
    }];
    let mut writer = StoreWriter::create(target, &features, &specs, TILING, false).unwrap();
    let mut indptr = vec![0_u64];
    let (mut indices, mut data) = (Vec::new(), Vec::new());
    for row in &rows {
        for &(feature, count) in row {
            indices.push(feature);
            data.push(count);
        }
        indptr.push(indices.len() as u64);
    }
    writer
        .push(&[CellBlock::from_u32(indptr, indices, data, N_FEATURES as u64).unwrap()])
        .unwrap();
    writer.finish(&cells, None).unwrap();
}

fn scan(store: &Path) -> Arc<Plan> {
    let schema = open_atlas_schema(store).unwrap();
    let feature_ids =
        FeatureIds::new(read_ids(store, TableAxis::Features, schema.n_features).unwrap());
    Plan::scan(store.display().to_string(), schema, feature_ids)
}

/// `normalize_total(1e4)` of `counts` into `norm`, then `log1p` of `norm` into `log1p`.
fn preprocess(store: &Path) -> Arc<Plan> {
    scan(store)
        .normalize_total(Some(TARGET_SUM), Some("counts"), "norm")
        .unwrap()
        .log1p(Some("norm"), "log1p")
        .unwrap()
}

/// The physical plan of `plan` reading only layer `log1p`.
fn physical(plan: &Arc<Plan>, rules: OptimizeOptions, blocks_in_flight: u64) -> PhysicalPlan {
    let output = Output::members(plan, [Member::Layer("log1p".to_owned())]).unwrap();
    physical_plan(
        &[output],
        rules,
        PhysicalOptions {
            blocks_in_flight: NonZeroU64::new(blocks_in_flight).unwrap(),
            ..PhysicalOptions::default()
        },
    )
}

fn threads(threads: usize) -> ExecuteOptions {
    ExecuteOptions::new(NonZeroUsize::new(threads).unwrap())
}

/// One row of a layer: (feature, value bits).
type Row = Vec<(u32, u32)>;

/// Every row of `layer`, in stream order, and the cell positions and block numbers.
fn rows_of(blocks: &[PipelineBlock], layer: &str) -> (Vec<u64>, Vec<u64>, Vec<Row>) {
    let mut cells = Vec::new();
    let mut numbers = Vec::new();
    let mut rows = Vec::new();
    for block in blocks {
        numbers.push(block.cell_block);
        cells.extend(&block.cells);
        let layer = &block.layers[layer];
        let CellValues::F32(values) = layer.data() else {
            panic!("{layer:?} is not float32")
        };
        for row in layer.indptr().windows(2) {
            let range = row[0] as usize..row[1] as usize;
            rows.push(
                layer.indices()[range.clone()]
                    .iter()
                    .zip(&values[range])
                    .map(|(&feature, value)| (feature, value.to_bits()))
                    .collect(),
            );
        }
    }
    (cells, numbers, rows)
}

/// `log1p(normalize_total(counts, 1e4))` by hand, each map's output rounded to f32,
/// `normalize_total` in scanpy's float32 steps (task 6.2).
fn expected_rows() -> Vec<Row> {
    counts()
        .iter()
        .map(|row| {
            let total: f64 = row.iter().map(|&(_, count)| f64::from(count)).sum();
            let divisor = total as f32 / TARGET_SUM as f32;
            let divisor = if divisor == 0.0 { 1.0 } else { divisor };
            row.iter()
                .map(|&(feature, count)| {
                    let normalized = count as f32 / divisor;
                    (feature, cytoplex_exec::log1p(normalized).to_bits())
                })
                .collect()
        })
        .collect()
}

fn collect(plan: &PhysicalPlan, options: ExecuteOptions) -> Vec<PipelineBlock> {
    Pipeline::new(plan, 0)
        .unwrap()
        .run(options)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

#[test]
fn stream_equals_the_maps_by_hand_on_any_thread_count() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let plan = preprocess(&store);
    let expected = expected_rows();
    let n_blocks = N_CELLS.div_ceil(64) as u64;
    for blocks_in_flight in [1, 2, 5] {
        let physical = physical(&plan, OptimizeOptions::ALL, blocks_in_flight);
        for thread_count in [1, 2, 4, 8] {
            let blocks = collect(&physical, threads(thread_count));
            let (cells, numbers, rows) = rows_of(&blocks, "log1p");
            assert_eq!(numbers, (0..n_blocks).collect::<Vec<_>>());
            assert_eq!(cells, (0..N_CELLS as u64).collect::<Vec<_>>());
            assert!(
                rows == expected,
                "threads={thread_count} in_flight={blocks_in_flight}"
            );
            // Only what the output reads comes out.
            assert!(blocks.iter().all(|block| block.layers.keys().eq(["log1p"])));
            assert!(rows[ZERO_CELL].is_empty());
        }
    }
}

#[test]
fn devices_auto_runs_the_same_bits_and_named_gpus_are_refused_first() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let mac = Devices::new(false, Some(WgpuBackend::Metal));
    let on = |request: DeviceRequest, devices: Devices| {
        let plan = preprocess(&store).on_device(request).unwrap();
        let output = Output::members(&plan, [Member::Layer("log1p".to_owned())]).unwrap();
        let options = PhysicalOptions {
            devices,
            ..PhysicalOptions::default()
        };
        physical_plan(&[output], OptimizeOptions::ALL, options)
    };
    // `auto` without a GPU: every step on the CPU, the same bits (R11).
    let cpu = rows_of(&collect(&on(DeviceRequest::Cpu, mac), threads(2)), "log1p");
    let auto = rows_of(
        &collect(&on(DeviceRequest::Auto, Devices::CPU_ONLY), threads(2)),
        "log1p",
    );
    assert!(auto == cpu, "auto without a GPU");
    assert!(cpu.2 == expected_rows());
    // Refused by `Pipeline::new`, before the store is opened.
    std::fs::remove_dir_all(store.join("layers")).unwrap();
    let mut cases = vec![
        (DeviceRequest::Cuda, mac, "CP-E504"),
        (DeviceRequest::Metal, Devices::CPU_ONLY, "CP-E504"),
    ];
    // A GPU "found" (injected) by a build without its runtime: the maps are placed on
    // it, and its kernels cannot start. `auto` leaves Metal to the CPU (task 12.7), so it
    // is tried on a found Vulkan, where it picks the GPU.
    if !cfg!(feature = "wgpu") {
        for request in [DeviceRequest::Metal, DeviceRequest::Wgpu] {
            cases.push((request, mac, "CP-E505"));
        }
        let vulkan = Devices::new(false, Some(WgpuBackend::Vulkan));
        cases.push((DeviceRequest::Auto, vulkan, "CP-E505"));
    }
    for (request, devices, code) in cases {
        let error = Pipeline::new(&on(request, devices), 0).err().unwrap();
        assert_eq!(error.code(), code, "{request} on {devices}: {error}");
    }
}

/// `preprocess`, then a cell filter on the `log1p` layer's totals and a feature's values
/// (no GPU kernel for the feature's values, task 9.10, so the whole filter stays on the
/// CPU) and a second `normalize_total` of `log1p` into `renorm`, reading the filter's
/// output.
fn alternating(store: &Path, request: DeviceRequest, devices: Devices) -> PhysicalPlan {
    let total = CellExpr::qc(Some("log1p".to_owned()), QcMetric::TotalCounts).unwrap();
    let expressed = Expr::binary(total, BinaryOp::Gt, Literal::Float(0.0)).unwrap();
    let value = CellExpr::feature_values(Some("log1p".to_owned()), "G0");
    let any_value = Expr::binary(value, BinaryOp::GtEq, Literal::Float(0.0)).unwrap();
    let expressed = Expr::binary(expressed, BinaryOp::And, any_value).unwrap();
    let plan = preprocess(store)
        .filter_cells(&expressed)
        .unwrap()
        .normalize_total(Some(TARGET_SUM), Some("log1p"), "renorm")
        .unwrap()
        .on_device(request)
        .unwrap();
    let layers = ["log1p", "renorm"].map(|layer| Member::Layer(layer.to_owned()));
    let output = Output::members(&plan, layers).unwrap();
    let options = PhysicalOptions {
        devices,
        ..PhysicalOptions::default()
    };
    physical_plan(&[output], OptimizeOptions::ALL, options)
}

#[test]
fn a_chain_alternating_devices_runs_like_the_cpu() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let layers = ["log1p", "renorm"];
    let run = |plan: &PhysicalPlan| {
        let blocks = collect(plan, threads(3));
        layers.map(|layer| rows_of(&blocks, layer))
    };
    let cpu = run(&alternating(&store, DeviceRequest::Cpu, Devices::CPU_ONLY));
    // The filter dropped the all-zero cell and kept the others.
    assert_eq!(cpu[0].0.len(), N_CELLS - 1);
    assert!(!cpu[0].0.contains(&(ZERO_CELL as u64)));
    // `auto` without a GPU: every step on the CPU, the same bits (R11).
    let auto = run(&alternating(&store, DeviceRequest::Auto, Devices::CPU_ONLY));
    assert!(auto == cpu, "auto without a GPU");
    // On each GPU found: the maps there, the filter on the CPU, each reading the
    // other's output through the host (rule 5), within 1e-6 relative of the CPU.
    let found = cytoplex_gpu::probe();
    let mut gpus = Vec::new();
    if found.cuda() {
        gpus.push((DeviceRequest::Cuda, Devices::new(true, None)));
    }
    if let Some(backend) = found.wgpu() {
        gpus.push((DeviceRequest::Wgpu, Devices::new(false, Some(backend))));
    }
    if gpus.is_empty() {
        eprintln!("SKIPPED alternating devices on a GPU: none found by this build ({found})");
        return;
    }
    for (request, devices) in gpus {
        // A named GPU has no kernel for the data filter: refused, never the CPU.
        let error = Pipeline::new(&alternating(&store, request, devices), 0)
            .err()
            .unwrap();
        assert_eq!(error.code(), "CP-E501", "{request}: {error}");
        assert!(error.to_string().contains("'filter_cells'"), "{error}");
    }
    let devices = found;
    let plan = alternating(&store, DeviceRequest::Auto, devices);
    let placed: Vec<bool> = plan
        .executions()
        .iter()
        .map(|execution| execution.device().unwrap().is_gpu())
        .collect();
    if !found.cuda() && found.wgpu() == Some(cytoplex_gpu::WgpuBackend::Metal) {
        // Task 12.7: `auto` keeps every step off Metal (measured slower than the CPU),
        // so it gives the CPU's bits.
        assert_eq!(placed, [false; 4], "{devices}");
        assert!(run(&plan) == cpu, "auto on metal: the cpu's bits");
        return;
    }
    // scan, maps (gpu), filter (cpu), normalize_total (gpu).
    assert_eq!(placed, [false, true, false, true], "{devices}");
    let on_gpu = run(&plan);
    for ((layer, on_gpu), cpu) in layers.iter().zip(&on_gpu).zip(&cpu) {
        assert_eq!(on_gpu.0, cpu.0, "{layer}: cells");
        assert_eq!(on_gpu.2.len(), cpu.2.len(), "{layer}: rows");
        let mut worst = 0.0_f64;
        let mut other_bits = 0_usize;
        for (gpu_row, cpu_row) in on_gpu.2.iter().zip(&cpu.2) {
            assert_eq!(gpu_row.len(), cpu_row.len(), "{layer}: structure");
            for (&(gpu_feature, gpu_bits), &(cpu_feature, cpu_bits)) in gpu_row.iter().zip(cpu_row)
            {
                assert_eq!(gpu_feature, cpu_feature, "{layer}: structure");
                let (gpu_value, cpu_value) = (
                    f64::from(f32::from_bits(gpu_bits)),
                    f64::from(f32::from_bits(cpu_bits)),
                );
                let error = (gpu_value - cpu_value).abs() / cpu_value.abs().max(f64::MIN_POSITIVE);
                worst = worst.max(error);
                other_bits += usize::from(gpu_bits != cpu_bits);
            }
        }
        assert!(
            worst <= 1e-6,
            "{devices} {layer}: worst relative error {worst:e}"
        );
        // The GPU's f32 arithmetic (9.2) gives other bits for some values: the steps
        // placed on it ran there, not on the CPU.
        assert!(
            other_bits > 0,
            "{devices} {layer}: the CPU's bits everywhere"
        );
        eprintln!(
            "{devices} alternating {layer}: worst relative error {worst:e}, {other_bits} values with other bits"
        );
    }
}

#[test]
fn fused_pass_equals_the_maps_one_by_one() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let plan = preprocess(&store);
    let fused = physical(&plan, OptimizeOptions::ALL, 2);
    let unfused = physical(&plan, OptimizeOptions::NONE, 2);
    let is_fused = |plan: &PhysicalPlan| {
        plan.optimized()
            .nodes()
            .iter()
            .any(|node| matches!(node.operation(), Operation::Fused { .. }))
    };
    assert!(is_fused(&fused) && !is_fused(&unfused));
    let fused_blocks = collect(&fused, threads(4));
    let unfused_blocks = collect(&unfused, threads(3));
    assert_eq!(
        rows_of(&fused_blocks, "log1p"),
        rows_of(&unfused_blocks, "log1p")
    );
    // Only what the output reads comes out, fused or not.
    assert!(
        unfused_blocks
            .iter()
            .all(|block| block.layers.keys().eq(["log1p"]))
    );
}

#[test]
fn a_scan_streams_the_stored_counts() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let plan = scan(&store);
    let output = Output::members(&plan, [Member::Layer("counts".to_owned())]).unwrap();
    let physical = physical_plan(&[output], OptimizeOptions::ALL, PhysicalOptions::default());
    let pipeline = Pipeline::new(&physical, 0).unwrap();
    assert_eq!(pipeline.layers(), ["counts"]);
    let mut stream = pipeline.run(threads(2)).unwrap();
    let mut rows = Vec::new();
    while let Some(block) = stream.next() {
        let block = block.unwrap();
        let counts = &block.layers["counts"];
        let CellValues::U32(values) = counts.data() else {
            panic!("counts are uint32")
        };
        for row in counts.indptr().windows(2) {
            let range = row[0] as usize..row[1] as usize;
            rows.push(
                counts.indices()[range.clone()]
                    .iter()
                    .copied()
                    .zip(values[range].iter().copied())
                    .collect::<Vec<_>>(),
            );
        }
        stream.recycle(block);
    }
    assert_eq!(rows, counts());
    // Recycled blocks are kept for later ones.
    assert!(stream.pool().free_blocks() > 0);
}

#[test]
fn every_node_runs_and_a_missing_output_is_refused() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let base = scan(&store);
    // `select_features` and the other 5.8 steps run now, sinks since 5.9, `scale` since
    // 6.4, `pca` since 6.5, `neighbors` since 6.6, `leiden`/`louvain` since 6.8, and a
    // clustering past a `take_cells` above its `neighbors` since 5.11 (the subgraph of
    // the kept cells, `embeddings_graphs.rs`).
    let leiden = base
        .pca(Some("counts"), "X_pca", 2, 0, None)
        .unwrap()
        .neighbors(neighbors_params(2))
        .unwrap()
        .take_cells((0..10).map(|cell| format!("c{cell}")))
        .unwrap()
        .cluster(cluster_params(ClusterMethod::Leiden, "connectivities"))
        .unwrap();
    let physical = PhysicalPlan::new(leiden.optimize(), PhysicalOptions::default());
    Pipeline::new(&physical, 0).unwrap();
    let physical = PhysicalPlan::new(base.optimize(), PhysicalOptions::default());
    let error = Pipeline::new(&physical, 1).unwrap_err();
    assert_eq!(error.code(), "CP-E215");
}

fn neighbors_params(n_neighbors: u64) -> Neighbors {
    Neighbors {
        embedding: "X_pca".to_owned(),
        n_components: None,
        n_neighbors,
        metric: Metric::Euclidean,
        search: NeighborSearch::Exact,
        seed: 0,
        key: None,
    }
}

fn cluster_params(method: ClusterMethod, graph: &str) -> Cluster {
    Cluster {
        restrict_to: None,
        n_iterations: None,
        method,
        graph: graph.to_owned(),
        resolution: 1.0,
        seed: 3,
        into: method.name().to_owned(),
    }
}

#[test]
fn a_missing_store_is_an_error_from_run() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let physical = physical(&preprocess(&store), OptimizeOptions::ALL, 2);
    let pipeline = Pipeline::new(&physical, 0).unwrap();
    std::fs::remove_dir_all(&store).unwrap();
    let error = pipeline.run(threads(2)).unwrap_err();
    assert!(error.code().starts_with("CP-E1"), "{error}");
}

/// Counts the storage requests and their bytes, as `crates/cytoplex-store/tests/it/tile_reader.rs` does.
struct CountingStore<S> {
    inner: S,
    reads: AtomicUsize,
    bytes: AtomicU64,
}

impl<S: ReadableStorageTraits> ReadableStorageTraits for CountingStore<S> {
    // `get` and `get_partial` default to `get_partial_many`, so every read passes here.
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        self.reads.fetch_add(ranges.len(), Ordering::SeqCst);
        let size = self.inner.size_key(key)?.unwrap_or(0);
        let bytes = ranges.iter().map(|range| range.length(size)).sum();
        self.bytes.fetch_add(bytes, Ordering::SeqCst);
        self.inner
            .get_partial_many(key, Box::new(ranges.into_iter()))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.inner.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.inner.supports_get_partial()
    }
}

/// The bytes a run of `plan` for `members` reads after its layers are opened.
fn bytes_streamed(store: &Path, plan: &Arc<Plan>, members: Vec<Member>) -> u64 {
    let output = Output::members(plan, members).unwrap();
    let physical = physical_plan(&[output], OptimizeOptions::ALL, PhysicalOptions::default());
    let storage = Arc::new(CountingStore {
        inner: FilesystemStore::new(store).unwrap(),
        reads: AtomicUsize::new(0),
        bytes: AtomicU64::new(0),
    });
    let read = |pipeline: &Pipeline| {
        let before = storage.bytes.load(Ordering::SeqCst);
        for block in pipeline.run_on(Arc::clone(&storage), threads(1)).unwrap() {
            block.unwrap();
        }
        storage.bytes.load(Ordering::SeqCst) - before
    };
    read(&Pipeline::new(&physical, 0).unwrap())
}

/// Issue 35: a run that reads some features reads their feature blocks only. The store has
/// three, of 128, 128 and 44 features; G290 and G299 are in the last.
#[test]
fn a_few_features_read_only_their_feature_blocks() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    // Chunks smaller than a tile: a default one holds most of this small layer.
    let options = LayerWriteOptions {
        nnz_chunk_size: 64,
        nnz_shard_size: 4096,
        ..LayerWriteOptions::default()
    };
    write_store_with(&store, options);
    let atlas = scan(&store);
    let layer = || vec![Member::Layer("counts".to_owned())];
    let whole = bytes_streamed(&store, &atlas, layer());

    let value = atlas
        .resolve(&CellExpr::feature_values(Some("counts".to_owned()), "G290"))
        .unwrap();
    let pulled = atlas.with_cells([("value".to_owned(), value)]).unwrap();
    let one = bytes_streamed(
        &store,
        &pulled,
        vec![Member::CellColumn("value".to_owned())],
    );
    let selected = atlas
        .select_features(["G299", "G290"].map(str::to_owned))
        .unwrap();
    let two = bytes_streamed(&store, &selected, layer());
    for some in [one, two] {
        assert!(some * 2 < whole, "read {some} of {whole} bytes");
    }
    // The layer itself is still read whole beside the feature.
    let both = bytes_streamed(&store, &pulled, layer());
    assert_eq!(both, whole);
}

#[test]
fn a_slow_consumer_stops_the_reading() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let physical = physical(&preprocess(&store), OptimizeOptions::ALL, 1);
    let pipeline = Pipeline::new(&physical, 0).unwrap();
    let storage = Arc::new(CountingStore {
        inner: FilesystemStore::new(&store).unwrap(),
        reads: AtomicUsize::new(0),
        bytes: AtomicU64::new(0),
    });
    let mut stream = pipeline.run_on(Arc::clone(&storage), threads(4)).unwrap();
    let opened = storage.reads.load(Ordering::SeqCst);
    let first = stream.next().unwrap().unwrap();
    assert_eq!(first.cell_block, 0);
    std::thread::sleep(Duration::from_millis(300));
    let while_waiting = storage.reads.load(Ordering::SeqCst) - opened;
    let blocks = 1 + stream.count();
    let total = storage.reads.load(Ordering::SeqCst) - opened;
    assert_eq!(blocks, 16);
    // One block in flight: the producer reads block 1, then waits to hand it over;
    // it reads block 2 only after the consumer takes block 1.
    let per_block = total / blocks;
    assert!(
        while_waiting <= 2 * per_block + per_block / 2,
        "read {while_waiting} of {total} requests while the consumer held block 0"
    );
}

#[test]
fn dropping_the_stream_stops_the_producer() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let physical = physical(&preprocess(&store), OptimizeOptions::ALL, 1);
    let pipeline = Pipeline::new(&physical, 0).unwrap();
    let storage = Arc::new(CountingStore {
        inner: FilesystemStore::new(&store).unwrap(),
        reads: AtomicUsize::new(0),
        bytes: AtomicU64::new(0),
    });
    let mut stream = pipeline.run_on(Arc::clone(&storage), threads(2)).unwrap();
    stream.next().unwrap().unwrap();
    // Drop joins the producer: it must return, having read only a few blocks.
    drop(stream);
    let after_drop = storage.reads.load(Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(storage.reads.load(Ordering::SeqCst), after_drop);
}

#[test]
fn blocks_in_flight_is_capped_by_the_cell_blocks() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let physical = physical(&preprocess(&store), OptimizeOptions::ALL, u64::MAX);
    let pipeline = Pipeline::new(&physical, 0).unwrap();
    assert_eq!(pipeline.blocks_in_flight().get(), 16);
    let (_, _, rows) = rows_of(&collect(&physical, threads(2)), "log1p");
    assert!(rows == expected_rows());
}

/// `highly_variable_genes` with no cell left (every cell filtered out) is refused,
/// batched or not, every flavour (bug-hunter: batched `seurat_v3` panicked, batched
/// `seurat` lost its batch columns).
#[test]
fn highly_variable_genes_over_no_cell_is_refused() {
    use cytoplex_core::{BinaryOp, CellExpr, Expr, Literal};
    use cytoplex_plan::HvgFlavor;
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let none = Expr::binary(
        CellExpr::column("cell_id"),
        BinaryOp::Eq,
        Literal::String("no such cell".to_owned()),
    )
    .unwrap();
    let empty = scan(&store).filter_cells(&none).unwrap();
    for flavor in [
        HvgFlavor::Seurat,
        HvgFlavor::CellRanger,
        HvgFlavor::SeuratV3,
    ] {
        for batch_key in [None, Some("cell_id")] {
            let plan = empty
                .highly_variable_genes(Some("counts"), flavor, Some(2), batch_key)
                .unwrap();
            let output =
                Output::members(&plan, [Member::FeatureColumn("highly_variable".to_owned())])
                    .unwrap();
            let physical =
                physical_plan(&[output], OptimizeOptions::ALL, PhysicalOptions::default());
            let Err(error) = Pipeline::new(&physical, 0).unwrap().run(threads(2)) else {
                panic!("{flavor:?} {batch_key:?}: ran over no cell");
            };
            assert_eq!(error.code(), "CP-E215", "{flavor:?} {batch_key:?}: {error}");
            assert!(error.to_string().contains("no cell"), "{error}");
        }
    }
}

#[test]
fn umap_lays_out_the_connectivities_of_the_neighbors_below() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let neighbors = Neighbors {
        embedding: "X_pca".to_owned(),
        n_components: Some(2),
        n_neighbors: 4,
        metric: Metric::Euclidean,
        search: NeighborSearch::Exact,
        seed: 0,
        key: None,
    };
    let pca = preprocess(&store)
        .pca(Some("log1p"), "X_pca", 3, 0, None)
        .unwrap();
    let graphs = pca.neighbors(neighbors.clone()).unwrap();
    let params = Umap {
        n_epochs: Some(50),
        seed: 3,
        ..Umap::default()
    };
    let plan = graphs.umap(params.clone()).unwrap();
    let found_graph = node_statistics(
        &plan,
        Member::Graph("connectivities".to_owned()),
        1,
        |statistics| match statistics {
            NodeStatistics::Neighbors(neighbors) => Some((**neighbors).clone()),
            _ => None,
        },
    );
    let embedding = node_statistics(
        &plan,
        Member::Embedding("X_pca".to_owned()),
        1,
        |statistics| match statistics {
            NodeStatistics::Pca(pca) => Some((**pca).clone()),
            _ => None,
        },
    );
    let data: Vec<f32> = embedding
        .embedding()
        .chunks(3)
        .flat_map(|row| row[..2].iter().copied())
        .collect();
    let expected = umap_layout(
        found_graph.connectivities(),
        Some((&data, 2, Metric::Euclidean)),
        &params,
    )
    .unwrap();
    for threads_count in [1, 4] {
        let found = node_statistics(
            &plan,
            Member::Embedding("X_umap".to_owned()),
            threads_count,
            |statistics| match statistics {
                NodeStatistics::Umap(umap) => Some((**umap).clone()),
                _ => None,
            },
        );
        assert_eq!(found.cells(), found_graph.cells());
        assert_eq!(found.layout(), &expected);
        assert_eq!(found.layout().embedding().len(), N_CELLS * 2);
    }

    // umap lays out connectivities, not distances.
    let distances = graphs
        .umap(Umap {
            graph: "distances".to_owned(),
            ..params.clone()
        })
        .unwrap();
    let physical = PhysicalPlan::new(distances.optimize(), PhysicalOptions::default());
    let error = Pipeline::new(&physical, 0).unwrap_err();
    assert_eq!(error.code(), "CP-E215");
    assert!(error.to_string().contains("distances graph"), "{error}");
    // The layout of the kept cells lays out the graph between them (5.11).
    let taken = graphs
        .take_cells((0..10).map(|cell| format!("c{cell}")))
        .unwrap()
        .umap(params)
        .unwrap();
    let found = node_statistics(
        &taken,
        Member::Embedding("X_umap".to_owned()),
        1,
        |statistics| match statistics {
            NodeStatistics::Umap(umap) => Some((**umap).clone()),
            _ => None,
        },
    );
    assert_eq!(found.cells(), (0..10).collect::<Vec<u64>>());
    assert_eq!(found.layout().embedding().len(), 10 * 2);
}

/// The statistics of the first node `pick` takes, run on `threads` threads.
fn node_statistics<T>(
    plan: &Arc<Plan>,
    member: Member,
    threads_count: usize,
    pick: impl Fn(&NodeStatistics) -> Option<T>,
) -> T {
    let output = Output::members(plan, [member]).unwrap();
    let physical = physical_plan(&[output], OptimizeOptions::ALL, PhysicalOptions::default());
    let stream = Pipeline::new(&physical, 0)
        .unwrap()
        .run(threads(threads_count))
        .unwrap();
    stream
        .statistics()
        .iter()
        .find_map(|(_, statistics)| pick(statistics))
        .unwrap()
}

#[test]
fn neighbors_search_the_embedding_of_the_pca_below() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let pca = preprocess(&store)
        .pca(Some("log1p"), "X_pca", 3, 0, None)
        .unwrap();
    let params = Neighbors {
        embedding: "X_pca".to_owned(),
        n_components: Some(2),
        n_neighbors: 4,
        metric: Metric::Euclidean,
        search: NeighborSearch::Exact,
        seed: 0,
        key: None,
    };
    let plan = pca.neighbors(params.clone()).unwrap();
    let embedding = node_statistics(
        &plan,
        Member::Embedding("X_pca".to_owned()),
        1,
        |statistics| match statistics {
            NodeStatistics::Pca(pca) => Some((**pca).clone()),
            _ => None,
        },
    );
    let expected = nearest_neighbors(embedding.embedding(), 3, &params).unwrap();
    for threads_count in [1, 4] {
        let found = node_statistics(
            &plan,
            Member::Graph("distances".to_owned()),
            threads_count,
            |statistics| match statistics {
                NodeStatistics::Neighbors(neighbors) => Some((**neighbors).clone()),
                _ => None,
            },
        );
        assert_eq!(found.cells(), embedding.cells());
        assert_eq!(found.distances(), &expected);
        assert_eq!(found.distances().indices().len(), N_CELLS * 3);
        // 6.7: the connectivities weight that same graph.
        assert_eq!(found.connectivities(), &connectivities(&expected));
    }

    // The graph of the kept cells searches the embedding's rows of those cells (5.11).
    let taken = pca
        .take_cells((0..10).map(|cell| format!("c{cell}")))
        .unwrap()
        .neighbors(params.clone())
        .unwrap();
    let found = node_statistics(
        &taken,
        Member::Graph("distances".to_owned()),
        1,
        |statistics| match statistics {
            NodeStatistics::Neighbors(neighbors) => Some((**neighbors).clone()),
            _ => None,
        },
    );
    assert_eq!(found.cells(), (0..10).collect::<Vec<u64>>());
    let kept: Vec<f32> = embedding.embedding()[..10 * 3].to_vec();
    assert_eq!(
        found.distances(),
        &nearest_neighbors(&kept, 3, &params).unwrap()
    );
}

#[test]
fn clusterings_label_the_cells_of_the_graph_below() {
    use cytoplex_core::{BinaryOp, CellExpr, Expr, Literal};
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let neighbors = preprocess(&store)
        .pca(Some("log1p"), "X_pca", 3, 0, None)
        .unwrap()
        .neighbors(neighbors_params(8))
        .unwrap();
    let graphs = node_statistics(
        &neighbors,
        Member::Graph("connectivities".to_owned()),
        1,
        |statistics| match statistics {
            NodeStatistics::Neighbors(neighbors) => Some((**neighbors).clone()),
            _ => None,
        },
    );
    for (method, graph) in [
        (ClusterMethod::Leiden, "connectivities"),
        (ClusterMethod::Louvain, "connectivities"),
        (ClusterMethod::Leiden, "distances"),
    ] {
        let params = cluster_params(method, graph);
        let expected = match graph {
            "distances" => cluster(CellGraph::from(graphs.distances()), &params),
            _ => cluster(CellGraph::from(graphs.connectivities()), &params),
        }
        .unwrap();
        assert!(expected.n_clusters() > 1, "{method:?} on {graph}");
        let plan = neighbors.cluster(params.clone()).unwrap();
        let column = Member::CellColumn(params.into.clone());
        for threads_count in [1, 4] {
            let found =
                node_statistics(
                    &plan,
                    column.clone(),
                    threads_count,
                    |statistics| match statistics {
                        NodeStatistics::Cluster(found) => Some((**found).clone()),
                        _ => None,
                    },
                );
            assert_eq!(found.cells(), graphs.cells());
            assert_eq!(found.clustering(), &expected, "{method:?} on {graph}");
            // Every block carries the labels as an `Enum` column of all clusters.
            let output = Output::members(&plan, [column.clone()]).unwrap();
            let physical =
                physical_plan(&[output], OptimizeOptions::ALL, PhysicalOptions::default());
            let blocks = collect(&physical, threads(threads_count));
            let mut labels: Vec<(u64, String)> = Vec::new();
            for block in &blocks {
                let values = block.columns.column(&params.into).unwrap();
                let DataType::Enum(categories, _) = values.dtype() else {
                    panic!("labels are an Enum, not {:?}", values.dtype())
                };
                let names: Vec<&str> = categories.categories().values_iter().collect();
                let numbers: Vec<String> = (0..expected.n_clusters())
                    .map(|label| label.to_string())
                    .collect();
                assert_eq!(names, numbers);
                let values = values.cast(&DataType::String).unwrap();
                let values = values.str().unwrap();
                for (row, cell) in block.cells.iter().enumerate() {
                    labels.push((*cell, values.get(row).unwrap().to_owned()));
                }
            }
            let expected_labels: Vec<(u64, String)> = graphs
                .cells()
                .iter()
                .zip(expected.labels())
                .map(|(&cell, label)| (cell, label.to_string()))
                .collect();
            assert_eq!(labels, expected_labels);
        }
    }

    // A filter on the labels keeps the cells of cluster 0.
    let params = cluster_params(ClusterMethod::Leiden, "connectivities");
    let expected = cluster(CellGraph::from(graphs.connectivities()), &params).unwrap();
    let kept = neighbors
        .cluster(params)
        .unwrap()
        .filter_cells(
            &Expr::binary(
                CellExpr::column("leiden"),
                BinaryOp::Eq,
                Literal::String("0".to_owned()),
            )
            .unwrap(),
        )
        .unwrap();
    let output = Output::members(&kept, [Member::CellColumn("leiden".to_owned())]).unwrap();
    let physical = physical_plan(&[output], OptimizeOptions::ALL, PhysicalOptions::default());
    let cells: Vec<u64> = collect(&physical, threads(3))
        .iter()
        .flat_map(|block| block.cells.clone())
        .collect();
    let in_cluster_0: Vec<u64> = graphs
        .cells()
        .iter()
        .zip(expected.labels())
        .filter(|(_, label)| **label == 0)
        .map(|(&cell, _)| cell)
        .collect();
    assert_eq!(cells, in_cluster_0);
}
