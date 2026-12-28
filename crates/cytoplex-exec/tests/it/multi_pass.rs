//! Task 5.4: multi-pass operators.
//!
//! Done when: HVG on fixtures needs exactly the passes `explain()` reports. Each
//! fixture (synthetic, pbmc3k; written as `.h5ad` by `tests/fixtures`, converted at
//! 1024 x 4096 tiles) runs `highly_variable_genes` of every flavour through the
//! executor over a storage wrapper that records every tile read (`indptr`, `indices`
//! and `data` chunk keys and byte ranges, memory/counting_tile_reads.md). One pass is
//! what a plain scan of the layer reads; the HVG run must read exactly `P` times every
//! range of that pass, with `P` the statistics passes `explain()` reports for the HVG
//! node (1 for `seurat`/`cell_ranger`, 2 for `seurat_v3`), which is also
//! `estimate().passes()`. With a median `normalize_total` below HVG, one pass more;
//! with an output reading a layer, a final pass more. The statistics equal the same
//! sums by hand over the stream, on 1 and 4 threads. Needs Python with anndata
//! (`uv run cargo test`); skips where it has no wheels (exit code 77).
//!
//! On a small store written here: a median `normalize_total` (alone, fused with
//! `log1p`, and without fusion) equals `normalize_total(median)` by hand, bit for bit,
//! in two passes over the store.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};

use cytoplex_core::{BinaryOp, CellExpr, Expr, FeatureIds, Literal, Tiling};
use cytoplex_exec::{
    CellValues, ExecuteOptions, FeatureMoments, NodeStatistics, Pipeline, PipelineBlock, Statistics,
};
use cytoplex_plan::{
    Explain, HvgFlavor, Member, OptimizeOptions, Output, PhysicalOptions, PhysicalPlan, Plan,
    ScoreGenes, physical_plan,
};
use cytoplex_store::{
    CellBlock, ConvertOptions, LayerSpec, LayerWriteOptions, StoreWriter, TableAxis, ValueDtype,
    convert, open_atlas_schema, read_ids,
};
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::{MaybeBytesIterator, ReadableStorageTraits, StorageError, StoreKey};

/// Every tile read: (chunk key, byte range) -> times read.
type Reads = BTreeMap<(String, String), u64>;

/// Records the reads of tile chunks (`layers/<layer>/{indptr,indices,data}/c/...`).
struct RecordingStore<S> {
    inner: S,
    reads: Mutex<Reads>,
}

impl<S> RecordingStore<S> {
    fn new(inner: S) -> Arc<Self> {
        Arc::new(Self {
            inner,
            reads: Mutex::new(Reads::new()),
        })
    }

    fn take(&self) -> Reads {
        std::mem::take(&mut *self.reads.lock().unwrap())
    }
}

impl<S: ReadableStorageTraits> ReadableStorageTraits for RecordingStore<S> {
    // `get` and `get_partial` default to `get_partial_many`, so every read passes here.
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let name = key.as_str();
        let tile = name.starts_with("layers/")
            && ["/indptr/c/", "/indices/c/", "/data/c/"]
                .iter()
                .any(|array| name.contains(array));
        if tile {
            let mut reads = self.reads.lock().unwrap();
            for range in &ranges {
                *reads
                    .entry((name.to_owned(), format!("{range:?}")))
                    .or_default() += 1;
            }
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

/// How many passes `reads` makes, each reading exactly what `one_pass` reads.
fn passes(reads: &Reads, one_pass: &Reads) -> u64 {
    assert!(!one_pass.is_empty(), "a pass reads tiles");
    let (key, once) = one_pass.iter().next().unwrap();
    let passes = reads.get(key).copied().unwrap_or(0) / once;
    let expected: Reads = one_pass
        .iter()
        .map(|(key, count)| (key.clone(), count * passes))
        .filter(|(_, count)| *count > 0)
        .collect();
    assert_eq!(
        reads, &expected,
        "the run is not {passes} whole passes over the store"
    );
    passes
}

fn threads(threads: usize) -> ExecuteOptions {
    ExecuteOptions::new(NonZeroUsize::new(threads).unwrap())
}

/// Every pass streams from the store (no held store, task 12.10), so the reads count
/// the passes the plan makes.
fn options() -> PhysicalOptions {
    PhysicalOptions {
        blocks_in_flight: NonZeroU64::new(2).unwrap(),
        hold_store_bytes: 0,
        ..PhysicalOptions::default()
    }
}

/// Run output 0 of `physical` over `storage`; the blocks, the statistics and the tile
/// reads.
fn run(
    physical: &PhysicalPlan,
    storage: &Arc<RecordingStore<FilesystemStore>>,
    options: ExecuteOptions,
) -> (Vec<PipelineBlock>, Statistics, Reads) {
    storage.take();
    let stream = Pipeline::new(physical, 0)
        .unwrap()
        .run_on(Arc::clone(storage), options)
        .unwrap();
    let statistics = stream.statistics().clone();
    let blocks = stream.collect::<Result<Vec<_>, _>>().unwrap();
    (blocks, statistics, storage.take())
}

fn scan(store: &Path) -> Arc<Plan> {
    let schema = open_atlas_schema(store).unwrap();
    let feature_ids =
        FeatureIds::new(read_ids(store, TableAxis::Features, schema.n_features).unwrap());
    Plan::scan(store.display().to_string(), schema, feature_ids)
}

fn layer_output(plan: &Arc<Plan>, layer: &str) -> PhysicalPlan {
    let output = Output::members(plan, [Member::Layer(layer.to_owned())]).unwrap();
    physical_plan(&[output], OptimizeOptions::ALL, options())
}

/// The statistics passes `explain()` reports for each node, by name.
fn explained_statistics_passes(plan: &Plan, physical: &PhysicalPlan) -> Vec<(&'static str, u32)> {
    Explain::new(plan, physical)
        .optimized()
        .iter()
        .map(|node| (node.name, node.statistics_passes))
        .collect()
}

/// Cells, per-feature sums and per-feature sums of squares.
type Moments = (u64, Vec<f64>, Vec<f64>);

/// Per-feature moments of `layer` over `blocks` by hand, each value through `transform`,
/// summed as task 5.6 promises: each store cell block's cells in cell order (a leaf),
/// then the leaves in the tree [`tree`] describes.
fn moments_by_hand(
    blocks: &[PipelineBlock],
    layer: &str,
    n_features: usize,
    transform: impl Fn(usize, f64) -> f64,
    float32: bool,
) -> (u64, Vec<f64>, Vec<f64>) {
    let mut leaves: Vec<(u64, Moments)> = Vec::new();
    for block in blocks {
        if leaves
            .last()
            .is_none_or(|(cell_block, _)| *cell_block != block.cell_block)
        {
            leaves.push((
                block.cell_block,
                (0, vec![0.0; n_features], vec![0.0; n_features]),
            ));
        }
        let (_, (cells, sums, squares)) = leaves.last_mut().unwrap();
        let layer = &block.layers[layer];
        *cells += block.cells.len() as u64;
        let values: Vec<f64> = match layer.data() {
            CellValues::F32(values) => values.iter().map(|&v| f64::from(v)).collect(),
            CellValues::U32(values) => values.iter().map(|&v| f64::from(v)).collect(),
        };
        for (&feature, value) in layer.indices().iter().zip(values) {
            let value = transform(feature as usize, value);
            // A first pass squares each value in float32, as scanpy's numba kernel
            // squares float32 data (task 6.3).
            let square = if float32 {
                f64::from(value as f32 * value as f32)
            } else {
                value * value
            };
            sums[feature as usize] += value;
            squares[feature as usize] += square;
        }
    }
    let leaves: Vec<_> = leaves.into_iter().map(|(_, leaf)| leaf).collect();
    if leaves.is_empty() {
        return (0, vec![0.0; n_features], vec![0.0; n_features]);
    }
    tree(&leaves)
}

/// The leaves combined as task 5.6 documents: the tree of the first `p` leaves plus
/// the tree of the rest, `p` the largest power of two below their number.
fn tree(leaves: &[Moments]) -> Moments {
    if leaves.len() == 1 {
        return leaves[0].clone();
    }
    let mut split = 1;
    while split * 2 < leaves.len() {
        split *= 2;
    }
    let (left, right) = (tree(&leaves[..split]), tree(&leaves[split..]));
    let add = |left: &[f64], right: &[f64]| -> Vec<f64> {
        left.iter()
            .zip(right)
            .map(|(left, right)| left + right)
            .collect()
    };
    (
        left.0 + right.0,
        add(&left.1, &right.1),
        add(&left.2, &right.2),
    )
}

fn assert_moments(moments: &FeatureMoments, by_hand: &(u64, Vec<f64>, Vec<f64>)) {
    assert_eq!(moments.n_cells(), by_hand.0);
    assert!(moments.sums() == by_hand.1.as_slice(), "sums differ");
    assert!(
        moments.sums_of_squares() == by_hand.2.as_slice(),
        "sums of squares differ"
    );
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
fn hvg_on_fixtures_needs_exactly_the_passes_explain_reports() {
    let work = tempfile::tempdir().unwrap();
    let mut report = Vec::new();
    for name in ["synthetic", "pbmc3k"] {
        let h5ad = work.path().join(format!("{name}.h5ad"));
        if !write_h5ad(name, &h5ad) {
            eprintln!("skipped: anndata is not installed on this platform");
            return;
        }
        let store = work.path().join(format!("{name}.cpx"));
        let convert_options = ConvertOptions {
            tiling: Tiling {
                cell_block_size: 1024,
                feature_block_size: 4096,
            },
            ..ConvertOptions::default()
        };
        convert(&h5ad, &store, &convert_options).unwrap();
        let storage = RecordingStore::new(FilesystemStore::new(&store).unwrap());
        let schema = open_atlas_schema(&store).unwrap();
        let layer = schema.layers[0].name.clone();
        let n_features = usize::try_from(schema.n_features).unwrap();
        let base = scan(&store);

        // One pass: the scan of the layer alone (task 5.2), as explain() says.
        let scan_physical = layer_output(&base, &layer);
        assert_eq!(
            explained_statistics_passes(&base, &scan_physical),
            [("SCAN", 0)]
        );
        let (counts, _, one_pass) = run(&scan_physical, &storage, threads(2));
        let log_normalized = base
            .normalize_total(Some(1e4), Some(&layer), "norm")
            .unwrap()
            .log1p(Some("norm"), "log1p")
            .unwrap();
        let (logged, _, logged_reads) = run(
            &layer_output(&log_normalized, "log1p"),
            &storage,
            threads(2),
        );
        assert_eq!(passes(&logged_reads, &one_pass), 1);

        let median = base
            .normalize_total(None, Some(&layer), "norm")
            .unwrap()
            .log1p(Some("norm"), "log1p")
            .unwrap();
        let cases = [
            ("seurat", &log_normalized, HvgFlavor::Seurat, "log1p"),
            (
                "cell_ranger",
                &log_normalized,
                HvgFlavor::CellRanger,
                "log1p",
            ),
            ("seurat_v3", &base, HvgFlavor::SeuratV3, layer.as_str()),
            ("seurat after a median", &median, HvgFlavor::Seurat, "log1p"),
        ];
        for (case, input, flavor, hvg_layer) in cases {
            if flavor == HvgFlavor::CellRanger && name == "pbmc3k" {
                // pbmc3k's features seen in no cell give equal percentile edges, refused as
                // scanpy (6.3); hvg_parity.rs runs it on the features in >= 3 cells.
                continue;
            }
            let plan = input
                .highly_variable_genes(Some(hvg_layer), flavor, Some(100), None)
                .unwrap();
            // An output of HVG's feature columns: no final pass.
            let columns = Output::members(
                &plan,
                [
                    Member::FeatureColumn("highly_variable".to_owned()),
                    Member::FeatureColumn("means".to_owned()),
                ],
            )
            .unwrap();
            let physical = physical_plan(&[columns], OptimizeOptions::ALL, options());
            let explained = explained_statistics_passes(&plan, &physical);
            let hvg_passes = explained
                .iter()
                .find(|(node, _)| *node == "HIGHLY_VARIABLE_GENES")
                .unwrap()
                .1;
            let explained_total: u32 = explained.iter().map(|(_, passes)| passes).sum();
            // Passes a held input saves (task 5.12: seurat_v3 reads its input once).
            let saved: u32 = physical
                .executions()
                .iter()
                .map(|execution| execution.passes_saved())
                .sum();
            let (blocks, statistics, reads) = run(&physical, &storage, threads(1));
            let measured = passes(&reads, &one_pass);
            report.push(format!(
                "{name} {case}: explain() HVG statistics passes {hvg_passes}, all nodes \
                 {explained_total}, saved {saved}; estimate() {}; measured {measured}",
                physical.estimate().passes()
            ));
            let expected_hvg = if flavor == HvgFlavor::SeuratV3 { 2 } else { 1 };
            assert_eq!(hvg_passes, expected_hvg, "{case}");
            assert_eq!(saved, expected_hvg - 1, "{case}");
            assert_eq!(measured, u64::from(explained_total - saved), "{case}");
            assert_eq!(measured, u64::from(physical.estimate().passes()), "{case}");
            if case != "seurat after a median" {
                assert_eq!(measured, u64::from(hvg_passes - saved), "{case}");
            }
            if flavor == HvgFlavor::SeuratV3 {
                // Streamed on both passes instead: two passes, the same statistics.
                let streamed = PhysicalOptions {
                    hold_inputs: false,
                    ..options()
                };
                let columns = Output::members(
                    &plan,
                    [
                        Member::FeatureColumn("highly_variable".to_owned()),
                        Member::FeatureColumn("means".to_owned()),
                    ],
                )
                .unwrap();
                let streamed = physical_plan(&[columns], OptimizeOptions::ALL, streamed);
                let (_, streamed_statistics, streamed_reads) = run(&streamed, &storage, threads(3));
                assert_eq!(passes(&streamed_reads, &one_pass), 2, "{case} streamed");
                assert_eq!(
                    format!("{streamed_statistics:?}"),
                    format!("{statistics:?}"),
                    "{case}: held and streamed statistics"
                );
            }
            // The output's stream read nothing: cells only.
            assert!(blocks.iter().all(|block| block.layers.is_empty()));

            // The statistics are the sums by hand, on any thread count.
            let hvg_node = physical.optimized().outputs()[0].node();
            let Some(NodeStatistics::HighlyVariableGenes(hvg)) = statistics.get(hvg_node) else {
                panic!("{case}: no HVG statistics")
            };
            assert_eq!(hvg.flavor(), flavor);
            match flavor {
                HvgFlavor::Seurat if case == "seurat" => {
                    let by_hand = moments_by_hand(
                        &logged,
                        "log1p",
                        n_features,
                        |_, value| f64::from(value.exp_m1() as f32),
                        true,
                    );
                    assert_moments(hvg.moments(), &by_hand);
                }
                HvgFlavor::CellRanger => {
                    let by_hand =
                        moments_by_hand(&logged, "log1p", n_features, |_, value| value, true);
                    assert_moments(hvg.moments(), &by_hand);
                }
                HvgFlavor::SeuratV3 => {
                    let by_hand =
                        moments_by_hand(&counts, &layer, n_features, |_, value| value, true);
                    assert_moments(hvg.moments(), &by_hand);
                    let clipped = hvg.clipped().unwrap();
                    let clip = clipped.clip();
                    let by_hand = moments_by_hand(
                        &counts,
                        &layer,
                        n_features,
                        |feature, value| value.min(clip[feature]),
                        false,
                    );
                    assert_moments(clipped.moments(), &by_hand);
                }
                // Compared with scanpy in tests/test_pearson_residuals.py.
                HvgFlavor::PearsonResiduals => unreachable!("not one of the cases"),
                HvgFlavor::Seurat => {
                    let Some(NodeStatistics::MedianTotal(target)) =
                        statistics.iter().find_map(|(_, s)| {
                            matches!(s, NodeStatistics::MedianTotal(_)).then_some(s)
                        })
                    else {
                        panic!("no median")
                    };
                    assert!(target.is_finite() && *target > 0.0);
                }
            }
            let (_, on_four, _) = run(&physical, &storage, threads(4));
            // Debug text: the feature columns hold NaN (6.3), which `==` never equals.
            assert_eq!(
                format!("{on_four:?}"),
                format!("{statistics:?}"),
                "{case}: same statistics on 4 threads"
            );

            // An output reading a layer adds the final pass.
            let all = physical_plan(&[Output::all(&plan)], OptimizeOptions::ALL, options());
            let (blocks, _, reads) = run(&all, &storage, threads(2));
            assert_eq!(
                passes(&reads, &one_pass),
                u64::from(explained_total - saved) + 1,
                "{case}: final pass"
            );
            assert_eq!(
                passes(&reads, &one_pass),
                u64::from(all.estimate().passes())
            );
            assert!(blocks.iter().all(|block| block.layers.contains_key(&layer)));
        }
    }
    eprintln!("{}", report.join("\n"));
}

// A small store: median `normalize_total` by hand.

const N_CELLS: usize = 700;
const N_FEATURES: usize = 200;
const ZERO_CELL: usize = 3;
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

/// The counts, one sparse row per cell: (feature, count) with increasing features.
fn counts() -> Vec<Vec<(u32, u32)>> {
    let mut random = Lcg(11);
    (0..N_CELLS)
        .map(|cell| {
            (0..N_FEATURES as u32)
                .filter_map(|feature| {
                    let draw = random.next();
                    (cell != ZERO_CELL && draw.is_multiple_of(7))
                        .then_some((feature, 1 + (draw / 7 % 30) as u32))
                })
                .collect()
        })
        .collect()
}

fn write_store(target: &Path) {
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
        options: LayerWriteOptions::default(),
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

/// `np.median` of the positive cell totals, and `log1p(normalize_total(counts,
/// median))` by hand as value bits (each map's output rounded to f32).
fn median_by_hand() -> (f64, Vec<Vec<(u32, u32)>>) {
    let rows = counts();
    let totals: Vec<f64> = rows
        .iter()
        .map(|row| row.iter().map(|&(_, count)| f64::from(count)).sum())
        .collect();
    let mut positive: Vec<f64> = totals.iter().copied().filter(|t| *t > 0.0).collect();
    positive.sort_by(f64::total_cmp);
    let n = positive.len();
    let median = if n % 2 == 1 {
        positive[n / 2]
    } else {
        // numpy's float32 mean of the two middle totals (task 6.2).
        f64::from((positive[n / 2 - 1] as f32 + positive[n / 2] as f32) / 2.0)
    };
    // scanpy's float32 steps (task 6.2): f32 total / f32 median, value / that in f32.
    let expected = rows
        .iter()
        .zip(&totals)
        .map(|(row, total)| {
            let divisor = *total as f32 / median as f32;
            let divisor = if divisor == 0.0 { 1.0 } else { divisor };
            row.iter()
                .map(|&(feature, count)| {
                    let normalized = count as f32 / divisor;
                    (feature, cytoplex_exec::log1p(normalized).to_bits())
                })
                .collect()
        })
        .collect();
    (median, expected)
}

/// Every row of `layer` as (feature, value bits).
fn rows_of(blocks: &[PipelineBlock], layer: &str) -> Vec<Vec<(u32, u32)>> {
    let mut rows = Vec::new();
    for block in blocks {
        let layer = &block.layers[layer];
        let CellValues::F32(values) = layer.data() else {
            panic!("not float32")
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
    rows
}

#[test]
fn a_median_normalize_total_runs_a_statistics_pass_then_its_apply_pass() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let storage = RecordingStore::new(FilesystemStore::new(&store).unwrap());
    let base = scan(&store);
    let (_, _, one_pass) = run(&layer_output(&base, "counts"), &storage, threads(2));
    let (median, expected) = median_by_hand();
    let plan = base
        .normalize_total(None, Some("counts"), "norm")
        .unwrap()
        .log1p(Some("norm"), "log1p")
        .unwrap();
    let output = Output::members(&plan, [Member::Layer("log1p".to_owned())]).unwrap();
    // Fused (a statistics pass, then the fused apply pass) and one map at a time.
    for rules in [OptimizeOptions::ALL, OptimizeOptions::NONE] {
        let physical = physical_plan(std::slice::from_ref(&output), rules, options());
        for n_threads in [1, 3] {
            let (blocks, statistics, reads) = run(&physical, &storage, threads(n_threads));
            assert!(rows_of(&blocks, "log1p") == expected, "{rules:?}");
            assert_eq!(
                statistics.iter().map(|(_, s)| s).collect::<Vec<_>>(),
                [&NodeStatistics::MedianTotal(median)]
            );
            assert_eq!(passes(&reads, &one_pass), 2);
            assert_eq!(physical.estimate().passes(), 2);
        }
        // Holding the store (task 12.10): one read of it, the same blocks.
        let held = physical_plan(
            std::slice::from_ref(&output),
            rules,
            PhysicalOptions {
                hold_store_bytes: u64::MAX,
                ..options()
            },
        );
        assert_eq!(held.estimate().passes(), 1);
        assert_eq!(held.estimate().passes_saved(), 1);
        for n_threads in [1, 3] {
            let (blocks, _, reads) = run(&held, &storage, threads(n_threads));
            assert!(rows_of(&blocks, "log1p") == expected, "{rules:?} held");
            assert_eq!(passes(&reads, &one_pass), 1);
        }
    }
    // A median alone, as the output.
    let alone = base.normalize_total(None, Some("counts"), "norm").unwrap();
    let (blocks, _, reads) = run(&layer_output(&alone, "norm"), &storage, threads(2));
    assert_eq!(passes(&reads, &one_pass), 2);
    let norm_rows = rows_of(&blocks, "norm");
    let totals: f64 = norm_rows[0]
        .iter()
        .map(|&(_, bits)| f64::from(f32::from_bits(bits)))
        .sum();
    assert!(
        (totals - median).abs() < median * 1e-5,
        "{totals} vs {median}"
    );
}

/// Task 5.12: `pca` holds its input (after `normalize_total` and `log1p`) and reads the
/// store once for all of its passes; under a memory limit below what holding needs it
/// streams every pass, as before. Both give the same bits, on 1 and 3 threads.
/// The whole passes `reads` makes, and its reads beyond them.
fn passes_and_rest(reads: &Reads, one_pass: &Reads) -> (u64, u64) {
    let passes = one_pass
        .iter()
        .map(|(key, once)| reads.get(key).copied().unwrap_or(0) / once)
        .min()
        .unwrap_or(0);
    let once: u64 = one_pass.values().sum();
    (passes, reads.values().sum::<u64>() - passes * once)
}

#[test]
fn a_held_pca_reads_the_store_once_and_a_tight_limit_streams() {
    use std::num::NonZeroU64 as Bytes;

    use cytoplex_plan::{MemoryLimit, PCA_MAX_POWER_ITERATIONS};

    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let storage = RecordingStore::new(FilesystemStore::new(&store).unwrap());
    let base = scan(&store);
    let (_, _, one_pass) = run(&layer_output(&base, "counts"), &storage, threads(2));
    let plan = base
        .normalize_total(Some(1e4), Some("counts"), "norm")
        .unwrap()
        .log1p(Some("norm"), "log1p")
        .unwrap()
        .pca(Some("log1p"), "X_pca", 10, 0, None)
        .unwrap();
    let output = Output::members(&plan, [Member::Embedding("X_pca".to_owned())]).unwrap();
    let optimized = cytoplex_plan::optimize(std::slice::from_ref(&output), OptimizeOptions::ALL);
    let pca_node = optimized.nodes().len() - 1;

    let held = PhysicalPlan::new(optimized.clone(), options());
    assert!(held.executions()[pca_node].holds_input());
    let explained = Explain::new(&plan, &held).to_string();
    assert!(explained.contains("input held"), "{explained}");
    let estimate = held.estimate();
    assert_eq!(estimate.passes(), 1);
    assert_eq!(estimate.passes_saved(), 1 + PCA_MAX_POWER_ITERATIONS);
    assert!(estimate.held_memory() > 0);
    let (_, held_statistics, reads) = run(&held, &storage, threads(1));
    assert_eq!(passes(&reads, &one_pass), 1, "held: one read of the store");
    let pca_statistics = |statistics: &Statistics| match statistics.get(pca_node) {
        Some(NodeStatistics::Pca(pca)) => (**pca).clone(),
        _ => panic!("no pca statistics"),
    };
    let held_pca = pca_statistics(&held_statistics);

    // A limit below the smallest plan holding the input, at the smallest streaming one:
    // only streaming fits. The smallest of each over the shapes the fit tries (1 or 2
    // blocks in flight, every halving of the blocks down to 64 cells): a held input costs some bytes per
    // block, so its smallest plan need not be at one cell (task 5.18).
    let smallest = |hold_inputs: bool| {
        let mut cells = Some(4_096_u64);
        let mut smallest = u64::MAX;
        while let Some(block_cells) = cells {
            for in_flight in [1, 2] {
                let peak = PhysicalPlan::new(
                    optimized.clone(),
                    PhysicalOptions {
                        blocks_in_flight: Bytes::new(in_flight).unwrap(),
                        max_block_cells: Bytes::new(block_cells),
                        hold_inputs,
                        ..options()
                    },
                )
                .estimate()
                .process_memory();
                smallest = smallest.min(peak);
            }
            cells = (block_cells > 64).then_some(block_cells / 2);
        }
        smallest
    };
    let streamed_peak = smallest(false);
    assert!(streamed_peak < smallest(true));
    let limit = MemoryLimit::new(Bytes::new(streamed_peak).unwrap());
    let limited = PhysicalPlan::within_memory_limit(optimized, options(), limit, 0).unwrap();
    assert!(!limited.executions()[pca_node].holds_input());
    assert!(
        !Explain::new(&plan, &limited)
            .to_string()
            .contains("input held")
    );
    assert_eq!(limited.estimate().passes(), 2 + PCA_MAX_POWER_ITERATIONS);
    for n_threads in [1, 3] {
        let (_, statistics, reads) = run(&limited, &storage, threads(n_threads));
        // Every pass but those after the basis spans the 200 features streams again, and
        // the first cells are read once more, for the layer's baseline (issue #29).
        let (whole, sample) = passes_and_rest(&reads, &one_pass);
        assert!(whole > 1, "streamed under the limit");
        let once: u64 = one_pass.values().sum();
        assert!(
            sample < once,
            "{sample} reads beyond the passes, {once} in one"
        );
        assert_eq!(pca_statistics(&statistics), held_pca, "{n_threads} threads");
        let (_, statistics, reads) = run(&held, &storage, threads(n_threads));
        assert_eq!(passes(&reads, &one_pass), 1);
        assert_eq!(pca_statistics(&statistics), held_pca, "{n_threads} threads");
    }
}

/// A cell column taken from an embedding reads no layer, so the stream that gives it is no
/// pass over the store and the store is not held for it: `select("X_pca:0")` held a
/// whole decoded layer beside the PCA's input. A column or a filter that does read a
/// layer is a second pass, which the held store saves.
#[test]
fn a_column_of_an_embedding_is_no_pass_over_the_store() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let storage = RecordingStore::new(FilesystemStore::new(&store).unwrap());
    let base = scan(&store);
    let (_, _, one_pass) = run(&layer_output(&base, "counts"), &storage, threads(2));
    // A second pass may read `indptr` by the feature, so only the entries' reads count.
    let data_reads = |reads: &Reads| -> u64 {
        let data = reads.iter().filter(|((key, _), _)| key.contains("/data/"));
        data.map(|(_, count)| count).sum()
    };
    let component = CellExpr::embedding("X_pca", 0);
    let value = CellExpr::feature_values(Some("counts".to_owned()), "G0");
    let kept = Expr::binary(value.clone(), BinaryOp::Gt, Literal::Float(-1.0)).unwrap();
    let pca = base.pca(Some("counts"), "X_pca", 10, 0, None).unwrap();
    let filtered = base
        .filter_cells(&kept)
        .unwrap()
        .pca(Some("counts"), "X_pca", 10, 0, None)
        .unwrap();
    let mut firsts = Vec::new();
    for (name, plan, extra, store_passes) in [
        ("embedding", &pca, None, 1),
        ("embedding and feature", &pca, Some(value), 2),
        ("filter below", &filtered, None, 2),
    ] {
        let columns: Vec<_> = std::iter::once(("p0".to_owned(), component.clone()))
            .chain(extra.map(|value| ("g0".to_owned(), value)))
            .collect();
        let members = (columns.iter()).map(|(name, _)| Member::CellColumn(name.clone()));
        let members: Vec<_> = members.collect();
        let plan = plan.with_cells(columns).unwrap();
        let output = Output::members(&plan, members).unwrap();
        for hold_store_bytes in [0, u64::MAX] {
            let physical = physical_plan(
                std::slice::from_ref(&output),
                OptimizeOptions::ALL,
                PhysicalOptions {
                    hold_store_bytes,
                    ..options()
                },
            );
            let holds = hold_store_bytes > 0 && store_passes > 1;
            assert_eq!(physical.executions()[0].holds_input(), holds, "{name}");
            let expected = if holds { 1 } else { store_passes };
            let (blocks, statistics, reads) = run(&physical, &storage, threads(2));
            assert_eq!(
                data_reads(&reads),
                expected * data_reads(&one_pass),
                "{name}"
            );
            assert_eq!(u64::from(physical.estimate().passes()), expected, "{name}");
            let first: Vec<u32> = blocks
                .iter()
                .flat_map(|block| {
                    let column = block.columns.column("p0").unwrap();
                    let values = column.as_materialized_series().f32().unwrap().clone();
                    values.into_no_null_iter().collect::<Vec<_>>()
                })
                .map(f32::to_bits)
                .collect();
            let pca = statistics
                .iter()
                .find_map(|(_, statistics)| match statistics {
                    NodeStatistics::Pca(pca) => Some(pca),
                    _ => None,
                })
                .unwrap();
            let embedding: Vec<u32> = (pca.embedding().iter().step_by(10))
                .map(|value| value.to_bits())
                .collect();
            assert_eq!(first, embedding, "{name}");
            firsts.push(first);
        }
    }
    assert!(firsts.windows(2).all(|pair| pair[0] == pair[1]));
}

/// One statistics pass and a cell column computed from a layer are two passes over the
/// store, which the held store saves: the plan held it, and the run did not, so it read
/// the store twice where `estimate()` said once.
#[test]
fn a_column_of_a_layer_after_one_statistics_pass_holds_the_store() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("atlas.cpx");
    write_store(&store);
    let storage = RecordingStore::new(FilesystemStore::new(&store).unwrap());
    let base = scan(&store);
    let (_, _, one_pass) = run(&layer_output(&base, "counts"), &storage, threads(2));
    let data_reads = |reads: &Reads| -> u64 {
        let data = reads.iter().filter(|((key, _), _)| key.contains("/data/"));
        data.map(|(_, count)| count).sum()
    };
    let scaled = base.scale(Some("counts"), "scaled", true, None).unwrap();
    let value = CellExpr::feature_values(Some("scaled".to_owned()), "G0");
    let kept = Expr::binary(value.clone(), BinaryOp::Gt, Literal::Float(-1.0e6)).unwrap();
    let genes: Arc<[String]> = Arc::new(["G0".to_owned(), "G1".to_owned()]);
    let params = ScoreGenes {
        ctrl_size: 3,
        n_bins: 4,
        ..ScoreGenes::new(genes)
    };
    let score = params.into.clone();
    let raw = CellExpr::feature_values(Some("counts".to_owned()), "G0");
    let kept_raw = Expr::binary(raw, BinaryOp::Gt, Literal::Float(-1.0)).unwrap();
    for (name, plan, column, streamed) in [
        // No statistics pass: the filter's own pass, which no output reads a layer of
        // (`estimate()` said 0).
        (
            "filter",
            base.filter_cells(&kept_raw).unwrap(),
            "cell_id",
            1,
        ),
        (
            "scaled feature",
            scaled.with_cells([("g0".to_owned(), value)]).unwrap(),
            "g0",
            2,
        ),
        (
            "scaled filter",
            scaled.filter_cells(&kept).unwrap(),
            "cell_id",
            2,
        ),
        (
            "gene scores",
            base.score_genes(Some("counts"), params).unwrap(),
            score.as_str(),
            2,
        ),
    ] {
        let output = Output::members(&plan, vec![Member::CellColumn(column.to_owned())]).unwrap();
        let mut columns = Vec::new();
        for (hold_store_bytes, expected) in [(0, streamed), (u64::MAX, 1)] {
            let physical = physical_plan(
                std::slice::from_ref(&output),
                OptimizeOptions::ALL,
                PhysicalOptions {
                    hold_store_bytes,
                    ..options()
                },
            );
            assert_eq!(u64::from(physical.estimate().passes()), expected, "{name}");
            let (blocks, _, reads) = run(&physical, &storage, threads(2));
            assert_eq!(
                data_reads(&reads),
                expected * data_reads(&one_pass),
                "{name}, holding {hold_store_bytes} bytes"
            );
            let values: Vec<String> = blocks
                .iter()
                .map(|block| format!("{:?}", block.columns))
                .collect();
            columns.push(values);
        }
        assert_eq!(columns[0], columns[1], "{name}");
    }
}
