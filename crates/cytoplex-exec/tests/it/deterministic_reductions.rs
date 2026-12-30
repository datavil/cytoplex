//! Task 5.6: deterministic reductions.
//!
//! Done when: outputs are bit-identical at 1, 4 and all threads. Each store runs
//! plans with every statistics pass the executor has (a median `normalize_total`,
//! `highly_variable_genes` of every flavour, `seurat_v3`'s two passes) and an output
//! layer after a median, at 1, 4 and all threads, and also at other
//! `blocks_in_flight` and smaller blocks (`max_block_cells`, as a memory limit splits
//! them, task 5.5): the statistics and the output's values must be the same bits in
//! every run (compared by a fingerprint of every bit, independent of how the rows
//! are split into blocks). The stores: the synthetic and pbmc3k fixtures (written as
//! `.h5ad` by `tests/fixtures`, converted at 128-cell blocks so the tree has 4 and 22
//! leaves; skipped without anndata, exit code 77), and a small store written
//! here whose `float32` values span 13 orders of magnitude (so any change in the
//! order of additions changes the sums), read through a storage wrapper that delays
//! each tile read by a different amount per run, so threads finish in other orders.
//! A proptest draws threads, `blocks_in_flight` and block sizes on that store.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use cytoplex_core::{BinaryOp, CellExpr, FeatureIds, Literal, QcMetric, Tiling};
use cytoplex_exec::{
    CellValues, ExecuteOptions, FeatureMoments, HvgValues, NodeStatistics, Pipeline,
};
use cytoplex_plan::{
    AmbientRna, Dsb, GeneSet, GeneSetMethod, HvgFlavor, Member, OptimizeOptions, Output,
    PhysicalOptions, PhysicalPlan, Plan, ScoreGeneSets, ScoreGenes, Velocity, physical_plan,
};
use cytoplex_store::{
    CellBlock, ConvertOptions, LayerSpec, LayerWriteOptions, StoreWriter, TableAxis, ValueDtype,
    convert, open_atlas_schema, read_ids,
};
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};
use proptest::prelude::*;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::{MaybeBytesIterator, ReadableStorageTraits, StorageError, StoreKey};

/// Delays every read by 0 to 3 ms, by the key and the run's `seed`, so blocks of a
/// window finish in an order that changes from run to run.
struct DelayingStore<S> {
    inner: S,
    seed: u64,
}

impl<S: ReadableStorageTraits> ReadableStorageTraits for DelayingStore<S> {
    // `get` and `get_partial` default to `get_partial_many`, so every read passes here.
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        if self.seed > 0 {
            let mut hasher = DefaultHasher::new();
            (key.as_str(), self.seed).hash(&mut hasher);
            std::thread::sleep(Duration::from_micros(hasher.finish() % 3000));
        }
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

/// How one run is executed.
#[derive(Debug, Clone, Copy)]
struct RunOptions {
    threads: usize,
    blocks_in_flight: u64,
    max_block_cells: Option<u64>,
    /// Blocks cut in memory from whole reads (task 5.14).
    store_blocks_in_flight: Option<u64>,
    /// 0: no delays; otherwise the [`DelayingStore`]'s seed.
    delay_seed: u64,
}

impl RunOptions {
    fn threads(threads: usize) -> Self {
        Self {
            threads,
            blocks_in_flight: 2,
            max_block_cells: None,
            store_blocks_in_flight: None,
            delay_seed: 0,
        }
    }
}

fn all_threads() -> usize {
    std::thread::available_parallelism().map_or(1, NonZeroUsize::get)
}

fn scan(store: &Path) -> Arc<Plan> {
    let schema = open_atlas_schema(store).unwrap();
    let feature_ids =
        FeatureIds::new(read_ids(store, TableAxis::Features, schema.n_features).unwrap());
    Plan::scan(store.display().to_string(), schema, feature_ids)
}

/// The plans of every statistics pass the executor runs, by name: HVG feature columns
/// (statistics only; `cell_ranger` on the wide-ranging store, `seurat_v3` on counts) and a layer after a median
/// `normalize_total`.
fn cases(base: &Arc<Plan>, layer: &str, ids: &[String]) -> Vec<(&'static str, Output)> {
    let median = base
        .normalize_total(None, Some(layer), "norm")
        .unwrap()
        .log1p(Some("norm"), "log1p")
        .unwrap();
    let hvg = |input: &Arc<Plan>, hvg_layer: &str, flavor: HvgFlavor| {
        let plan = input
            .highly_variable_genes(Some(hvg_layer), flavor, Some(50), None)
            .unwrap();
        Output::members(&plan, [Member::FeatureColumn("highly_variable".to_owned())]).unwrap()
    };
    let mut cases = vec![
        (
            "median normalize_total, log1p",
            Output::members(&median, [Member::Layer("log1p".to_owned())]).unwrap(),
        ),
        (
            "seurat after a median",
            hvg(&median, "log1p", HvgFlavor::Seurat),
        ),
    ];
    // 6.3's refusals: seurat_v3 refuses non-counts (the wide-ranging store's `values`),
    // cell_ranger refuses equal percentile edges (the fixtures' many features seen in no
    // cell, as scanpy); each runs where its columns can be computed.
    if layer == "values" {
        cases.push(("cell_ranger", hvg(base, layer, HvgFlavor::CellRanger)));
    } else {
        cases.push(("seurat_v3", hvg(base, layer, HvgFlavor::SeuratV3)));
        let pearson = hvg(base, layer, HvgFlavor::PearsonResiduals);
        cases.push(("pearson_residuals", pearson));
        let residuals = base
            .normalize_pearson_residuals(Some(layer), "residuals", 100.0, None)
            .unwrap();
        let layer = Output::members(&residuals, [Member::Layer("residuals".to_owned())]);
        cases.push(("normalize_pearson_residuals", layer.unwrap()));
    }
    // Issue #87: the products of the cells' totals and the features, then the residuals.
    let depth = CellExpr::qc(Some(layer.to_owned()), QcMetric::TotalCounts).unwrap();
    let regressed = base
        .with_cells([("depth".to_owned(), depth)])
        .and_then(|plan| plan.regress_out(&["depth".to_owned()], Some(layer), "regressed"))
        .unwrap();
    let regressed = Output::members(&regressed, [Member::Layer("regressed".to_owned())]);
    cases.push(("regress_out", regressed.unwrap()));
    // Issue #90: the sums of the fit and the values above a percentile, whose subtrees come
    // from any thread. The layers stand in for two layers of moments.
    if layer != "values" {
        let positive = (base.normalize_total(Some(1e4), Some(layer), "s"))
            .and_then(|plan| plan.log1p(Some("s"), "u"))
            .unwrap();
        let velocity = positive
            .velocity(Velocity {
                spliced: "s".to_owned(),
                unspliced: "u".to_owned(),
                percentile: 80.0,
                ..Velocity::default()
            })
            .unwrap();
        let members = [
            Member::Layer("velocity".to_owned()),
            Member::FeatureColumn("velocity_gamma".to_owned()),
        ];
        cases.push(("velocity", Output::members(&velocity, members).unwrap()));
    }
    // Issue #39: sums, then the shares of the soup, over the cells of two clusters.
    if layer != "values" {
        let total = CellExpr::qc(Some(layer.to_owned()), QcMetric::TotalCounts).unwrap();
        let large = CellExpr::binary(total, BinaryOp::Gt, Literal::Int(2000)).unwrap();
        let params = AmbientRna {
            feature_ids: ids.to_vec().into(),
            ambient_counts: (0..ids.len()).map(|id| (id % 7) as f64).collect(),
            clusters: "large".to_owned(),
            contamination: Some(0.2),
            contamination_into: "contamination".to_owned(),
        };
        let corrected = base
            .with_cells([("large".to_owned(), large)])
            .unwrap()
            .remove_ambient(Some(layer), "corrected", params)
            .unwrap();
        let members = [
            Member::Layer("corrected".to_owned()),
            Member::CellColumn("contamination".to_owned()),
        ];
        cases.push((
            "remove_ambient",
            Output::members(&corrected, members).unwrap(),
        ));
        // Issue #61: the cells' backgrounds and their products with the proteins.
        let proteins: Vec<String> = ids.iter().take(40).cloned().collect();
        let n = proteins.len();
        let params = Dsb {
            means: vec![2.4; n].into(),
            stds: (0..n).map(|id| 0.2 + id as f64 / 90.0).collect(),
            denoise: true,
            isotype_controls: Arc::default(),
            feature_ids: proteins.clone().into(),
        };
        let normalized = (base.select_features(proteins).unwrap())
            .normalize_dsb(Some(layer), "dsb", params)
            .unwrap();
        cases.push((
            "normalize_dsb",
            Output::members(&normalized, [Member::Layer("dsb".to_owned())]).unwrap(),
        ));
    }
    // Issue #37: sums over the cells, then the cells' scores.
    let genes: Vec<String> = ids.iter().step_by(ids.len() / 9 + 1).cloned().collect();
    let score = base
        .score_genes(
            Some(layer),
            ScoreGenes {
                ctrl_size: 3,
                n_bins: 4,
                ..ScoreGenes::new(genes.clone())
            },
        )
        .unwrap();
    let ulm = ScoreGeneSets {
        sets: Arc::new([GeneSet {
            name: "a".to_owned(),
            weights: Some(genes.iter().map(|gene| gene.len() as f64 - 3.3).collect()),
            targets: genes,
        }]),
        method: GeneSetMethod::Ulm,
        min_targets: 1,
        into: "ulm".to_owned(),
    };
    let ulm = base.score_gene_sets(Some(layer), ulm).unwrap();
    for (name, plan, column) in [
        ("score_genes", score, "score"),
        ("score_gene_sets", ulm, "ulm_a"),
    ] {
        let column = Member::CellColumn(column.to_owned());
        cases.push((name, Output::members(&plan, [column]).unwrap()));
    }
    cases
}

fn moments_bits(moments: &FeatureMoments, hasher: &mut DefaultHasher) {
    moments.n_cells().hash(hasher);
    for value in moments.sums().iter().chain(moments.sums_of_squares()) {
        value.to_bits().hash(hasher);
    }
}

/// Run `output` and fingerprint every bit of its statistics and of its rows (cell,
/// features, value bits; the same however the rows are split into blocks), with the
/// number of statistics values seen.
fn fingerprint(store: &Path, output: &Output, options: RunOptions) -> (u64, usize) {
    let physical_options = PhysicalOptions {
        blocks_in_flight: NonZeroU64::new(options.blocks_in_flight).unwrap(),
        max_block_cells: options
            .max_block_cells
            .map(|cells| NonZeroU64::new(cells).unwrap()),
        store_blocks_in_flight: options
            .store_blocks_in_flight
            .map(|blocks| NonZeroU64::new(blocks).unwrap()),
        ..PhysicalOptions::default()
    };
    let physical: PhysicalPlan = physical_plan(
        std::slice::from_ref(output),
        OptimizeOptions::ALL,
        physical_options,
    );
    let storage = Arc::new(DelayingStore {
        inner: FilesystemStore::new(store).unwrap(),
        seed: options.delay_seed,
    });
    let stream = Pipeline::new(&physical, 0)
        .unwrap()
        .run_on(
            storage,
            ExecuteOptions::new(NonZeroUsize::new(options.threads).unwrap()),
        )
        .unwrap();
    let mut hasher = DefaultHasher::new();
    let mut n_statistics = 0;
    for (node, statistics) in stream.statistics().iter() {
        node.hash(&mut hasher);
        match statistics {
            NodeStatistics::MedianTotal(median) => {
                median.to_bits().hash(&mut hasher);
                n_statistics += 1;
            }
            NodeStatistics::HighlyVariableGenes(hvg) => {
                moments_bits(hvg.moments(), &mut hasher);
                n_statistics += hvg.moments().sums().len();
                if let Some(clipped) = hvg.clipped() {
                    for clip in clipped.clip() {
                        clip.to_bits().hash(&mut hasher);
                    }
                    moments_bits(clipped.moments(), &mut hasher);
                    n_statistics += clipped.clip().len();
                }
                if let Some(residuals) = hvg.residuals() {
                    moments_bits(residuals, &mut hasher);
                    n_statistics += residuals.sums().len();
                }
            }
            NodeStatistics::PearsonResiduals(model) => {
                model.clip().to_bits().hash(&mut hasher);
                for total in model.feature_totals() {
                    total.to_bits().hash(&mut hasher);
                }
                n_statistics += model.feature_totals().len();
            }
            NodeStatistics::RegressOut(fit) => {
                for coefficient in fit.coefficients().into_iter().flatten() {
                    coefficient.to_bits().hash(&mut hasher);
                    n_statistics += 1;
                }
            }
            NodeStatistics::Velocity(velocity) => {
                for (_, values) in velocity.columns() {
                    if let HvgValues::Float64(values) = values {
                        for value in values {
                            value.to_bits().hash(&mut hasher);
                            n_statistics += 1;
                        }
                    }
                }
            }
            NodeStatistics::Ambient(ambient) => {
                ambient.contamination().to_bits().hash(&mut hasher);
                n_statistics += 1;
            }
            NodeStatistics::Dsb(dsb) => {
                let found = [dsb.backgrounds(), dsb.slopes()].into_iter().flatten();
                for value in found.flatten() {
                    value.to_bits().hash(&mut hasher);
                    n_statistics += 1;
                }
            }
            NodeStatistics::GeneScores(scores) => {
                scores.n_targets().hash(&mut hasher);
                scores.reference_genes().hash(&mut hasher);
                n_statistics += usize::try_from(scores.n_features()).unwrap();
            }
            _ => panic!("a statistics kind this test does not know"),
        }
    }
    // Each column and the layers apart: a block split in two gives column a, column b,
    // layers, column a, column b, layers.
    let mut column_hashers: BTreeMap<String, DefaultHasher> = BTreeMap::new();
    let mut layers_hasher = DefaultHasher::new();
    for block in stream {
        let block = block.unwrap();
        for column in block.columns.columns() {
            let hasher = column_hashers.entry(column.name().to_string()).or_default();
            // The clusters of `remove_ambient` are booleans.
            if let Ok(values) = column.bool() {
                for (cell, value) in block.cells.iter().zip(values.iter()) {
                    (cell, value).hash(hasher);
                }
                continue;
            }
            let values = column.f64().unwrap();
            for (cell, value) in block.cells.iter().zip(values.iter()) {
                (cell, value.map(f64::to_bits)).hash(hasher);
            }
        }
        for (name, layer) in &block.layers {
            let values: Vec<u32> = match layer.data() {
                CellValues::F32(values) => values.iter().map(|value| value.to_bits()).collect(),
                CellValues::U32(values) => values.to_vec(),
            };
            for (row, cell) in block.cells.iter().enumerate() {
                let (start, end) = (
                    layer.indptr()[row] as usize,
                    layer.indptr()[row + 1] as usize,
                );
                (name, cell).hash(&mut layers_hasher);
                layer.indices()[start..end].hash(&mut layers_hasher);
                values[start..end].hash(&mut layers_hasher);
            }
        }
    }
    for (name, column) in column_hashers {
        (name, column.finish()).hash(&mut hasher);
    }
    layers_hasher.finish().hash(&mut hasher);
    (hasher.finish(), n_statistics)
}

/// Every case on `store` gives the same bits at every run option.
fn assert_bit_identical(name: &str, store: &Path, runs: &[RunOptions]) {
    let schema = open_atlas_schema(store).unwrap();
    let layer = schema.layers[0].name.clone();
    let base = scan(store);
    for (case, output) in cases(
        &base,
        &layer,
        &read_ids(store, TableAxis::Features, schema.n_features).unwrap(),
    ) {
        let (expected, n_statistics) = fingerprint(store, &output, RunOptions::threads(1));
        assert!(n_statistics > 0, "{name} {case}: no statistics computed");
        for &options in runs {
            assert_eq!(
                fingerprint(store, &output, options),
                (expected, n_statistics),
                "{name} {case}: other bits at {options:?} than on 1 thread"
            );
        }
    }
}

/// The runs every store is checked at: 1, 4 and all threads, then other windows,
/// smaller blocks and delayed reads.
fn runs() -> Vec<RunOptions> {
    let all = all_threads();
    vec![
        RunOptions::threads(4),
        RunOptions::threads(all),
        RunOptions {
            blocks_in_flight: 1,
            ..RunOptions::threads(all)
        },
        RunOptions {
            blocks_in_flight: 7,
            ..RunOptions::threads(all)
        },
        RunOptions {
            max_block_cells: Some(100),
            ..RunOptions::threads(4)
        },
        RunOptions {
            blocks_in_flight: 3,
            max_block_cells: Some(37),
            delay_seed: 1,
            ..RunOptions::threads(all)
        },
        // Parts cut from whole reads, alone and from reads split for a limit (5.14).
        RunOptions {
            blocks_in_flight: 7,
            store_blocks_in_flight: Some(2),
            ..RunOptions::threads(all)
        },
        RunOptions {
            blocks_in_flight: 5,
            max_block_cells: Some(37),
            store_blocks_in_flight: Some(1),
            delay_seed: 2,
            ..RunOptions::threads(4)
        },
    ]
}

/// Writes `load_fixture(name)` as `.h5ad` (anndata), or exits 77 without anndata.
const WRITE_H5AD: &str = "\
import sys
try:
    from fixtures.interop import to_anndata
except ImportError:
    sys.exit(77)
from fixtures.registry import load_fixture
to_anndata(load_fixture(sys.argv[1])).write_h5ad(sys.argv[2])
";

/// Write fixture `name` to `target`; `false` when anndata is not installed.
fn write_h5ad(name: &str, target: &Path) -> bool {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    let status = Command::new(std::env::var("PYTHON").unwrap_or_else(|_| "python".to_owned()))
        .current_dir(tests)
        .args(["-c", WRITE_H5AD, name])
        .arg(target)
        .status()
        .expect("run python (use `uv run cargo test`, or set PYTHON)");
    if status.code() == Some(77) {
        return false;
    }
    assert!(status.success(), "writing fixture {name} failed: {status}");
    true
}

#[test]
fn reductions_on_fixtures_are_bit_identical_at_1_4_and_all_threads() {
    let work = tempfile::tempdir().unwrap();
    for name in ["synthetic", "pbmc3k"] {
        let h5ad = work.path().join(format!("{name}.h5ad"));
        if !write_h5ad(name, &h5ad) {
            eprintln!("skipped: anndata is not installed on this platform");
            return;
        }
        let store = work.path().join(format!("{name}.cpx"));
        let convert_options = ConvertOptions {
            tiling: Tiling {
                cell_block_size: 128,
                feature_block_size: 4096,
            },
            ..ConvertOptions::default()
        };
        convert(&h5ad, &store, &convert_options).unwrap();
        assert_bit_identical(name, &store, &runs());
    }
}

const N_CELLS: usize = 700;
const N_FEATURES: usize = 200;
const TILING: Tiling = Tiling {
    cell_block_size: 64,
    feature_block_size: 128,
};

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

/// A store of `float32` values from 1e-6 to 1e7, about one entry in four stored.
fn write_store(target: &Path) {
    let mut random = Lcg(5);
    let mut indptr = vec![0_u64];
    let (mut indices, mut data) = (Vec::new(), Vec::new());
    for _ in 0..N_CELLS {
        for feature in 0..N_FEATURES as u32 {
            let draw = random.next();
            if draw.is_multiple_of(4) {
                let exponent = (draw / 4 % 14) as i32 - 6;
                let mantissa = 1.0 + (draw / 64 % 1000) as f32 / 1000.0;
                indices.push(feature);
                data.push(mantissa * 10_f32.powi(exponent));
            }
        }
        indptr.push(indices.len() as u64);
    }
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
        name: "values".to_owned(),
        dtype: ValueDtype::F32,
        options: LayerWriteOptions::default(),
    }];
    let mut writer = StoreWriter::create(target, &features, &specs, TILING, false).unwrap();
    writer
        .push(&[CellBlock::from_f32(indptr, indices, data, N_FEATURES as u64).unwrap()])
        .unwrap();
    writer.finish(&cells, None).unwrap();
}

#[test]
fn reductions_of_wide_ranging_values_are_bit_identical_however_threads_finish() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let mut runs = runs();
    for seed in 2..5 {
        runs.push(RunOptions {
            delay_seed: seed,
            ..RunOptions::threads(all_threads().max(4))
        });
        runs.push(RunOptions {
            max_block_cells: Some(1 + seed * 9),
            delay_seed: seed,
            ..RunOptions::threads(4)
        });
    }
    assert_bit_identical("wide-ranging store", &store, &runs);
}

/// A sequential sum over every cell (no leaves, no tree) differs in the last bits from
/// the tree's on the wide-ranging store: the test above can tell orders apart.
#[test]
fn the_wide_ranging_store_tells_summation_orders_apart() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let base = scan(&store);
    let plan = base
        .highly_variable_genes(Some("values"), HvgFlavor::CellRanger, Some(50), None)
        .unwrap();
    let output =
        Output::members(&plan, [Member::FeatureColumn("highly_variable".to_owned())]).unwrap();
    let physical = physical_plan(
        std::slice::from_ref(&output),
        OptimizeOptions::ALL,
        PhysicalOptions::default(),
    );
    let mut stream = Pipeline::new(&physical, 0)
        .unwrap()
        .run(ExecuteOptions::new(NonZeroUsize::new(2).unwrap()))
        .unwrap();
    let Some((_, NodeStatistics::HighlyVariableGenes(hvg))) = stream.statistics().iter().next()
    else {
        panic!("expected HVG statistics")
    };
    let tree_sums = hvg.moments().sums().to_vec();
    let mut sequential = vec![0.0_f64; N_FEATURES];
    let scan_output = Output::members(&base, [Member::Layer("values".to_owned())]).unwrap();
    let scan_physical = physical_plan(
        std::slice::from_ref(&scan_output),
        OptimizeOptions::ALL,
        PhysicalOptions::default(),
    );
    stream = Pipeline::new(&scan_physical, 0)
        .unwrap()
        .run(ExecuteOptions::new(NonZeroUsize::new(2).unwrap()))
        .unwrap();
    for block in stream {
        let block = block.unwrap();
        let layer = &block.layers["values"];
        let CellValues::F32(values) = layer.data() else {
            panic!("a float32 layer")
        };
        for (&feature, &value) in layer.indices().iter().zip(values) {
            sequential[feature as usize] += f64::from(value);
        }
    }
    let differing = tree_sums
        .iter()
        .zip(&sequential)
        .filter(|(tree, sequential)| tree.to_bits() != sequential.to_bits())
        .count();
    assert!(
        differing > N_FEATURES / 10,
        "only {differing} of {N_FEATURES} sums depend on the order"
    );
}

proptest! {
    // Blocks of at least 4 cells and delays only on more than one thread (one thread has
    // no order to change): 1-cell blocks with delayed reads took 25 to 50 s an output in
    // debug builds (task 10.1). `CYTOPLEX_PROPERTY_SCALE` runs more cases.
    #![proptest_config(crate::property_cases::config(12))]

    #[test]
    fn any_threads_window_and_block_size_give_the_same_bits(
        threads in 1_usize..=8,
        blocks_in_flight in 1_u64..=6,
        max_block_cells in proptest::option::of(4_u64..=80),
        store_blocks_in_flight in proptest::option::of(1_u64..=3),
        delay_seed in 0_u64..4,
    ) {
        let work = tempfile::tempdir().unwrap();
        let store = work.path().join("atlas.cpx");
        write_store(&store);
        let base = scan(&store);
        for (case, output) in cases(&base, "values", &read_ids(&store, TableAxis::Features, N_FEATURES as u64).unwrap()) {
            let expected = fingerprint(&store, &output, RunOptions::threads(1));
            let options = RunOptions {
                threads,
                blocks_in_flight,
                max_block_cells,
                store_blocks_in_flight,
                delay_seed: if threads > 1 { delay_seed } else { 0 },
            };
            prop_assert_eq!(fingerprint(&store, &output, options), expected, "{}", case);
        }
    }
}
