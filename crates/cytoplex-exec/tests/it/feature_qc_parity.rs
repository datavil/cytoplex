//! Task 6.13: the per-feature QC metrics and the `log1p_` QC columns match scanpy.
//!
//! On the 1.5 fixtures (synthetic and pbmc3k, written as `.h5ad` by `tests/fixtures`,
//! converted here; skipped without scanpy, exit code 77), cytoplex runs `scan ->
//! filter_cells(features_detected >= g) -> with_features(n_cells_by_counts, total_counts,
//! mean_counts, pct_dropout_by_counts, log1p_mean_counts, log1p_total_counts) ->
//! with_cells(total_counts, n_genes_by_counts and their log1p) ->
//! filter_features(cells_detected >= 3)`, and scanpy runs `filter_cells(min_genes=g)`,
//! `calculate_qc_metrics(log1p=True)` and `filter_genes(min_cells=3)`. The cell filter
//! comes first so the per-feature metrics are over the cells present, not the store's.
//! Detected cells are equal, the kept features are the same in the same order, and every
//! other column matches to `qc.values` (6.1's tolerance, `tests/parity/tolerances.toml`:
//! scanpy computes in
//! `float32`, cytoplex in `float64`, deviations.md "QC metric dtypes"). The same bits at 1
//! and all threads and at blocks of 37 cells (R11).

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in
// tests).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use cytoplex_core::{Axis, ColumnDtype, Tiling};
use cytoplex_core::{
    BinaryOp, CellExpr, Expr, FeatureExpr, FeatureIds, FeatureQcMetric, Literal, QcMetric,
};
use cytoplex_exec::{ExecuteOptions, Pipeline};
use cytoplex_plan::{Member, OptimizeOptions, Output, PhysicalOptions, Plan, physical_plan};
use cytoplex_store::{ConvertOptions, TableAxis, convert, open_atlas_schema, read_ids};
use polars::prelude::{DataFrame, DataType};

use crate::tolerances::tolerance;

/// Writes `load_fixture(name)` as `.h5ad`, then scanpy's cell filter, QC metrics
/// (`log1p=True`) and feature filter of it: the per-feature and per-cell columns (`f64`)
/// and the feature IDs `filter_genes(min_cells=3)` keeps (one per line), or exits 77
/// without scanpy.
const WRITE_FIXTURE: &str = "\
import sys
try:
    import scanpy as sc
    from fixtures.interop import to_anndata
except ImportError:
    sys.exit(77)
import warnings
import numpy as np
from fixtures.registry import load_fixture
name, h5ad, out, min_features = sys.argv[1:5]
adata = to_anndata(load_fixture(name))
adata.write_h5ad(h5ad)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    sc.pp.filter_cells(adata, min_genes=int(min_features))
    sc.pp.calculate_qc_metrics(adata, inplace=True, percent_top=None, log1p=True)
    keep, _ = sc.pp.filter_genes(adata, min_cells=3, inplace=False)
open(f'{out}/cells', 'w').write('\\n'.join(adata.obs_names))
open(f'{out}/features', 'w').write('\\n'.join(adata.var_names[keep]))
for key in ('n_cells_by_counts', 'total_counts', 'mean_counts', 'pct_dropout_by_counts', 'log1p_mean_counts', 'log1p_total_counts'):
    np.asarray(adata.var[key], dtype='<f8').tofile(f'{out}/feature-{key}')
for key in ('total_counts', 'n_genes_by_counts', 'log1p_total_counts', 'log1p_n_genes_by_counts'):
    np.asarray(adata.obs[key], dtype='<f8').tofile(f'{out}/cell-{key}')
";

/// The cell filter per fixture: the fewest features detected a kept cell has.
const FIXTURES: [(&str, u32); 2] = [("synthetic", 40), ("pbmc3k", 500)];

const FEATURE_COLUMNS: [&str; 6] = [
    "n_cells_by_counts",
    "total_counts",
    "mean_counts",
    "pct_dropout_by_counts",
    "log1p_mean_counts",
    "log1p_total_counts",
];

const CELL_COLUMNS: [&str; 4] = [
    "total_counts",
    "n_genes_by_counts",
    "log1p_total_counts",
    "log1p_n_genes_by_counts",
];

fn write_fixture(name: &str, h5ad: &Path, out: &Path, min_features: u32) -> bool {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    let status = Command::new(std::env::var("PYTHON").unwrap_or_else(|_| "python".to_owned()))
        .current_dir(tests)
        .args(["-c", WRITE_FIXTURE, name])
        .arg(h5ad)
        .arg(out)
        .arg(min_features.to_string())
        .status()
        .expect("run python (use `uv run cargo test`, or set PYTHON)");
    if status.code() == Some(77) {
        return false;
    }
    assert!(status.success(), "writing fixture {name} failed: {status}");
    true
}

fn read_floats(path: &Path) -> Vec<f64> {
    std::fs::read(path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect()
}

fn read_lines(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}

fn scan(store: &Path) -> Arc<Plan> {
    let schema = open_atlas_schema(store).unwrap();
    let feature_ids =
        FeatureIds::new(read_ids(store, TableAxis::Features, schema.n_features).unwrap());
    Plan::scan(store.display().to_string(), schema, feature_ids)
}

/// The plan up to the QC columns (every feature), and the same with scanpy's
/// `filter_genes(min_cells=3)` as a plan filter on top.
fn plans(store: &Path, layer: &str, min_features: u32) -> (Arc<Plan>, Arc<Plan>) {
    let cell = |metric| CellExpr::qc(Some(layer.to_owned()), metric).unwrap();
    let feature = |metric| FeatureExpr::qc(Some(layer.to_owned()), metric);
    let keep_cells = Expr::binary(
        cell(QcMetric::FeaturesDetected),
        BinaryOp::GtEq,
        Literal::Int(i64::from(min_features)),
    )
    .unwrap();
    let columns = scan(store)
        .filter_cells(&keep_cells)
        .unwrap()
        .with_features([
            (
                "n_cells_by_counts".to_owned(),
                feature(FeatureQcMetric::CellsDetected),
            ),
            (
                "total_counts".to_owned(),
                feature(FeatureQcMetric::TotalCounts),
            ),
            (
                "mean_counts".to_owned(),
                feature(FeatureQcMetric::MeanCounts),
            ),
            (
                "pct_dropout_by_counts".to_owned(),
                feature(FeatureQcMetric::PercentDropout),
            ),
            (
                "log1p_mean_counts".to_owned(),
                feature(FeatureQcMetric::MeanCounts).log1p().unwrap(),
            ),
            (
                "log1p_total_counts".to_owned(),
                feature(FeatureQcMetric::TotalCounts).log1p().unwrap(),
            ),
        ])
        .unwrap()
        .with_cells([
            ("total_counts".to_owned(), cell(QcMetric::TotalCounts)),
            (
                "n_genes_by_counts".to_owned(),
                cell(QcMetric::FeaturesDetected),
            ),
            (
                "log1p_total_counts".to_owned(),
                cell(QcMetric::TotalCounts).log1p().unwrap(),
            ),
            (
                "log1p_n_genes_by_counts".to_owned(),
                cell(QcMetric::FeaturesDetected).log1p().unwrap(),
            ),
        ])
        .unwrap();
    let keep_features = Expr::binary(
        feature(FeatureQcMetric::CellsDetected),
        BinaryOp::GtEq,
        Literal::Int(3),
    )
    .unwrap();
    let filtered = columns.filter_features(&keep_features).unwrap();
    (columns, filtered)
}

/// What cytoplex gives: cell IDs, feature IDs, and the bits of the feature and cell
/// columns.
#[derive(Debug, PartialEq)]
struct Result {
    cells: Vec<String>,
    features: Vec<String>,
    feature_columns: Vec<Vec<u64>>,
    cell_columns: Vec<Vec<u64>>,
}

fn bits(frame: &DataFrame, name: &str) -> Vec<u64> {
    let column = frame
        .column(name)
        .unwrap()
        .cast(&DataType::Float64)
        .unwrap();
    column
        .f64()
        .unwrap()
        .iter()
        .map(|value| value.unwrap().to_bits())
        .collect()
}

fn run(plan: &Arc<Plan>, store: &Path, threads: usize, max_block_cells: Option<u64>) -> Result {
    let members = FEATURE_COLUMNS
        .map(|name| Member::FeatureColumn(name.to_owned()))
        .into_iter()
        .chain(CELL_COLUMNS.map(|name| Member::CellColumn(name.to_owned())));
    let output = Output::members(plan, members).unwrap();
    let options = PhysicalOptions {
        max_block_cells: max_block_cells.and_then(NonZeroU64::new),
        ..PhysicalOptions::default()
    };
    let physical = physical_plan(std::slice::from_ref(&output), OptimizeOptions::ALL, options);
    let mut stream = Pipeline::new(&physical, 0)
        .unwrap()
        .run(ExecuteOptions::new(NonZeroUsize::new(threads).unwrap()))
        .unwrap();
    let n_cells = open_atlas_schema(store).unwrap().n_cells;
    let store_cells = read_ids(store, TableAxis::Cells, n_cells).unwrap();
    let mut cells = Vec::new();
    let mut cell_columns = vec![Vec::new(); CELL_COLUMNS.len()];
    for block in stream.by_ref() {
        let block = block.unwrap();
        cells.extend(
            block
                .cells
                .iter()
                .map(|cell| store_cells[*cell as usize].clone()),
        );
        for (values, name) in cell_columns.iter_mut().zip(CELL_COLUMNS) {
            values.extend(bits(&block.columns, name));
        }
    }
    let features = stream.features().expect("feature columns were computed");
    let ids = features
        .table()
        .column("feature_id")
        .unwrap()
        .str()
        .unwrap();
    Result {
        cells,
        features: ids.iter().map(|id| id.unwrap().to_owned()).collect(),
        feature_columns: FEATURE_COLUMNS
            .map(|name| bits(features.table(), name))
            .to_vec(),
        cell_columns,
    }
}

/// The worst relative difference of `cytoplex` from `scanpy` (both NaN is equal).
fn worst_difference(what: &str, cytoplex: &[u64], scanpy: &[f64]) -> f64 {
    assert_eq!(cytoplex.len(), scanpy.len(), "{what}: length");
    let mut worst = 0.0_f64;
    for (row, (cytoplex, scanpy)) in cytoplex.iter().zip(scanpy).enumerate() {
        let cytoplex = f64::from_bits(*cytoplex);
        if scanpy.is_nan() || cytoplex.is_nan() {
            assert!(
                cytoplex.is_nan() && scanpy.is_nan(),
                "{what} row {row}: {cytoplex} vs {scanpy}"
            );
            continue;
        }
        let difference = (cytoplex - scanpy).abs();
        assert!(
            difference <= tolerance("qc.values") * scanpy.abs(),
            "{what} row {row}: cytoplex {cytoplex} vs scanpy {scanpy}"
        );
        if difference > 0.0 {
            worst = worst.max(difference / scanpy.abs());
        }
    }
    worst
}

#[test]
fn feature_qc_and_log1p_columns_match_scanpy_on_fixtures() {
    let work = tempfile::tempdir().unwrap();
    let all = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    for (name, min_features) in FIXTURES {
        let h5ad = work.path().join(format!("{name}.h5ad"));
        let reference = work.path().join(format!("{name}-reference"));
        std::fs::create_dir(&reference).unwrap();
        if !write_fixture(name, &h5ad, &reference, min_features) {
            eprintln!("skipped: scanpy is not installed on this platform");
            return;
        }
        let store = work.path().join(format!("{name}.cpx"));
        let options = ConvertOptions {
            tiling: Tiling {
                cell_block_size: 256,
                feature_block_size: 4096,
            },
            ..ConvertOptions::default()
        };
        convert(&h5ad, &store, &options).unwrap();
        let (columns, filtered) = plans(&store, &options.layer, min_features);
        let schema = columns.output_schema();
        let dtype = |name: &str| schema.column(Axis::Features, name).unwrap().dtype;
        assert_eq!(dtype("n_cells_by_counts"), ColumnDtype::UInt32);
        for name in &FEATURE_COLUMNS[1..] {
            assert_eq!(dtype(name), ColumnDtype::Float64, "{name}");
        }

        let cytoplex = run(&columns, &store, 1, None);
        let n_cells = open_atlas_schema(&store).unwrap().n_cells as usize;
        let scanpy_cells = read_lines(&reference.join("cells"));
        assert!(
            !scanpy_cells.is_empty() && scanpy_cells.len() < n_cells,
            "{name}: the cell filter keeps some cells, not all"
        );
        assert_eq!(cytoplex.cells, scanpy_cells, "{name}: kept cells");
        let mut report = Vec::new();
        for (values, column) in cytoplex.feature_columns.iter().zip(FEATURE_COLUMNS) {
            let scanpy = read_floats(&reference.join(format!("feature-{column}")));
            let worst = worst_difference(&format!("{name} feature {column}"), values, &scanpy);
            report.push(format!("{column} {worst:.1e}"));
        }
        for (values, column) in cytoplex.cell_columns.iter().zip(CELL_COLUMNS) {
            let scanpy = read_floats(&reference.join(format!("cell-{column}")));
            let worst = worst_difference(&format!("{name} cell {column}"), values, &scanpy);
            report.push(format!("cell {column} {worst:.1e}"));
        }
        // Detected cells are counts: equal, not close.
        let scanpy_detected = read_floats(&reference.join("feature-n_cells_by_counts"));
        let detected: Vec<f64> = cytoplex.feature_columns[0]
            .iter()
            .map(|bits| f64::from_bits(*bits))
            .collect();
        assert_eq!(detected, scanpy_detected, "{name}: n_cells_by_counts");

        // `filter(cells_detected() >= 3)` is `filter_genes(min_cells=3)`.
        let kept = run(&filtered, &store, 1, None);
        let scanpy_features = read_lines(&reference.join("features"));
        assert!(
            !scanpy_features.is_empty() && scanpy_features.len() < cytoplex.features.len(),
            "{name}: the feature filter keeps some features, not all"
        );
        assert_eq!(kept.features, scanpy_features, "{name}: kept features");
        assert_eq!(
            kept.cells, cytoplex.cells,
            "{name}: the feature filter keeps cells"
        );
        eprintln!(
            "{name}: {} of {n_cells} cells, {} of {} features kept; worst relative differences: {}",
            cytoplex.cells.len(),
            kept.features.len(),
            cytoplex.features.len(),
            report.join(", ")
        );
        // The same bits on any number of threads and block size (R11).
        for (threads, max_block_cells) in [(all, None), (all, Some(37)), (2, Some(100))] {
            assert_eq!(
                run(&columns, &store, threads, max_block_cells),
                cytoplex,
                "{name} at {threads} threads, blocks {max_block_cells:?}"
            );
            assert_eq!(
                run(&filtered, &store, threads, max_block_cells),
                kept,
                "{name} filtered at {threads} threads, blocks {max_block_cells:?}"
            );
        }
    }
}
