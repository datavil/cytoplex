//! Task 6.3: highly variable genes.
//!
//! Done when: the selected feature sets equal scanpy's on fixtures. The synthetic and
//! pbmc3k fixtures (written as `.h5ad` by `tests/fixtures`, converted here; skipped
//! without anndata, exit code 77) run each flavour as the stored scanpy reference
//! `hvg` (`tests/fixtures/make_reference.py`): `n_top_genes` of the manifest, on features
//! seen in at least `min_cells_per_gene` cells (`select_features`, pbmc3k), `seurat` and
//! `cell_ranger` on `normalize_total(1e4) -> log1p`, `seurat_v3` on the counts; with
//! `batch_key="batch"` too on synthetic (pbmc3k has no batches). Every feature column
//! cytoplex writes is compared with scanpy's: `highly_variable`, the ranks (identical
//! features' ties aside, see `untie_ranks`) and the batch counts exactly, the statistics to
//! 1e-6 (relative; absolute for the normalised dispersions and variances, which are centred
//! on 0), measured and printed. Also the same bits at 1 and all threads and at blocks of 37
//! cells (R11).
//! Batched `seurat_v3` is compared with scanpy run live, on this platform's `log10`.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use cytoplex_core::{FeatureIds, Tiling};
use cytoplex_exec::{ExecuteOptions, Pipeline};
use cytoplex_plan::{
    HvgFlavor, Member, OptimizeOptions, Output, PhysicalOptions, Plan, hvg_columns, physical_plan,
};
use cytoplex_store::{ConvertOptions, TableAxis, convert, open_atlas_schema, read_ids};
use polars::prelude::{DataFrame, DataType};

use crate::tolerances::tolerance;

/// Writes `load_fixture(name)` as `.h5ad` and the `hvg` reference's arrays as raw
/// little-endian files (`f64` floats, `i64` ints, `u8` booleans, feature IDs one per
/// line), then prints `n_top_genes min_cells_per_gene target_sum`; exits 77 without
/// anndata.
const WRITE_FIXTURE: &str = "\
import sys
try:
    from fixtures.interop import to_anndata
except ImportError:
    sys.exit(77)
import json
import math
import numpy as np
from fixtures.make_reference import _filtered_counts, _frame_arrays
from fixtures.reference import load_reference
from fixtures.registry import load_fixture
name, h5ad, out = sys.argv[1:4]
to_anndata(load_fixture(name)).write_h5ad(h5ad)
manifest = json.load(open('fixtures/reference/manifest.json'))['references']
reference = load_reference(name, 'hvg')
adata = _filtered_counts(name)
if 'batch' in adata.obs.columns:
    # The stored batched seurat_v3 columns hold only with the log10 of the platform they
    # were made on, macOS: genes with tied means are one bit apart in log10, and the loess
    # splits there (memory/scanpy_hvg_numerics.md). So scanpy runs live, with the C
    # library's log10, which cytoplex calls too (numpy may have its own).
    import scanpy as sc
    # The first run compiles scanpy's numba code, which needs numpy's own log10.
    for log10 in [np.log10, np.vectorize(math.log10, otypes=[np.float64])]:
        np.log10 = log10
        live = sc.pp.highly_variable_genes(
            adata, flavor='seurat_v3', batch_key='batch', inplace=False,
            n_top_genes=manifest[name + '/hvg']['parameters']['n_top_genes'])
    for key, array in _frame_arrays(live, 'seurat_v3_by_batch').items():
        if sys.platform == 'darwin':
            np.testing.assert_array_equal(array, reference[key], err_msg=key)
        reference[key] = array
for key, array in reference.items():
    path = f\"{out}/{key.replace('/', '.')}\"
    kind = array.dtype.kind
    if kind == 'U':
        open(path, 'w').write('\\n'.join(array.tolist()))
    elif kind == 'b':
        np.asarray(array, dtype='u1').tofile(path)
    elif kind == 'f':
        np.asarray(array, dtype='<f8').tofile(path)
    else:
        np.asarray(array, dtype='<i8').tofile(path)
parameters = manifest[name + '/hvg']['parameters']
target = manifest[name + '/normalize_log1p']['parameters']['target_sum']
if 'batch' in adata.obs.columns:
    # Per feature, the widest tie of normalised variance inside one batch among the
    # ranks below n_top_genes: numpy orders those ties unstably.
    span = np.zeros(adata.n_vars, dtype='<i8')
    labels = adata.obs['batch'].astype(str)
    for label in sorted(labels.unique()):
        part = adata[(labels == label).to_numpy()].copy()
        result = sc.pp.highly_variable_genes(
            part, flavor='seurat_v3', n_top_genes=parameters['n_top_genes'], inplace=False)
        norm = result['variances_norm'].to_numpy()
        rank = np.argsort(np.argsort(-norm))
        values, counts = np.unique(norm, return_counts=True)
        width = dict(zip(values.tolist(), (counts - 1).tolist()))
        for feature in range(adata.n_vars):
            if rank[feature] < parameters['n_top_genes']:
                span[feature] = max(span[feature], width[norm[feature]])
    span.tofile(f'{out}/seurat_v3_by_batch.tie_span')
print(parameters['n_top_genes'], parameters['min_cells_per_gene'], target)
";

/// Write fixture `name` to `h5ad` and its reference to `out`; its `n_top_genes`,
/// `min_cells_per_gene` and `target_sum`, or `None` without anndata.
fn write_fixture(name: &str, h5ad: &Path, out: &Path) -> Option<(u64, u64, f64)> {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    let output = Command::new(std::env::var("PYTHON").unwrap_or_else(|_| "python".to_owned()))
        .current_dir(tests)
        .args(["-c", WRITE_FIXTURE, name])
        .arg(h5ad)
        .arg(out)
        .output()
        .expect("run python (use `uv run cargo test`, or set PYTHON)");
    if output.status.code() == Some(77) {
        return None;
    }
    assert!(
        output.status.success(),
        "writing fixture {name} failed: {output:?}"
    );
    let text = String::from_utf8(output.stdout).unwrap();
    let mut words = text.split_whitespace();
    Some((
        words.next().unwrap().parse().unwrap(),
        words.next().unwrap().parse().unwrap(),
        words.next().unwrap().parse().unwrap(),
    ))
}

fn read_bytes<const N: usize>(path: &Path) -> Vec<[u8; N]> {
    std::fs::read(path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .as_chunks::<N>()
        .0
        .to_vec()
}

fn read_f64(path: &Path) -> Vec<f64> {
    read_bytes::<8>(path)
        .into_iter()
        .map(f64::from_le_bytes)
        .collect()
}

/// cytoplex's `seurat_v3` ranks with ties resolved as scanpy's: features of exactly equal
/// normalised variance (scanpy's `variances_norm`, identical features) share their ranks
/// in an order numpy's unstable `argsort` picks (and that differs across platforms,
/// memory/fixture_references.md); cytoplex ranks them in feature order. Within each such
/// group the multisets of ranks must be equal; scanpy's ranks are then taken.
fn untie_ranks(cytoplex: &[f64], scanpy: &[f64], variances_norm: &[f64]) -> Vec<f64> {
    let mut groups: std::collections::BTreeMap<u64, Vec<usize>> = std::collections::BTreeMap::new();
    for (feature, value) in variances_norm.iter().enumerate() {
        groups.entry(value.to_bits()).or_default().push(feature);
    }
    let mut untied = cytoplex.to_vec();
    for features in groups.values().filter(|features| features.len() > 1) {
        let sorted = |ranks: &[f64]| -> Vec<u64> {
            let mut bits: Vec<u64> = features
                .iter()
                .map(|&feature| ranks[feature].to_bits())
                .collect();
            bits.sort_unstable();
            bits
        };
        if sorted(cytoplex) == sorted(scanpy) {
            for &feature in features {
                untied[feature] = scanpy[feature];
            }
        }
    }
    untied
}

fn scan(store: &Path) -> Arc<Plan> {
    let schema = open_atlas_schema(store).unwrap();
    let feature_ids =
        FeatureIds::new(read_ids(store, TableAxis::Features, schema.n_features).unwrap());
    Plan::scan(store.display().to_string(), schema, feature_ids)
}

/// The HVG plan of `flavor` over `base` (counts, the reference's features).
fn hvg_plan(
    base: &Arc<Plan>,
    flavor: HvgFlavor,
    n_top_genes: u64,
    batch_key: Option<&str>,
    target_sum: f64,
) -> Arc<Plan> {
    let layer = if flavor == HvgFlavor::SeuratV3 {
        Arc::clone(base)
    } else {
        base.normalize_total(Some(target_sum), Some("counts"), "normalized")
            .unwrap()
            .log1p(Some("normalized"), "log1p")
            .unwrap()
    };
    let input = if flavor == HvgFlavor::SeuratV3 {
        "counts"
    } else {
        "log1p"
    };
    layer
        .highly_variable_genes(Some(input), flavor, Some(n_top_genes), batch_key)
        .unwrap()
}

/// The feature table after running `plan` (its HVG columns among them).
fn run(
    plan: &Arc<Plan>,
    columns: &[String],
    threads: usize,
    block_cells: Option<u64>,
) -> DataFrame {
    run_holding(plan, columns, threads, block_cells, true)
}

/// [`run`], `seurat_v3`'s input held in memory (task 5.12, the default) or streamed on
/// both passes.
fn run_holding(
    plan: &Arc<Plan>,
    columns: &[String],
    threads: usize,
    block_cells: Option<u64>,
    hold_inputs: bool,
) -> DataFrame {
    let output = Output::members(
        plan,
        columns
            .iter()
            .map(|name| Member::FeatureColumn(name.clone())),
    )
    .unwrap();
    let options = PhysicalOptions {
        max_block_cells: block_cells.and_then(NonZeroU64::new),
        hold_inputs,
        ..PhysicalOptions::default()
    };
    let physical = physical_plan(std::slice::from_ref(&output), OptimizeOptions::ALL, options);
    let mut stream = Pipeline::new(&physical, 0)
        .unwrap()
        .run(ExecuteOptions::new(NonZeroUsize::new(threads).unwrap()))
        .unwrap();
    let features = stream
        .features()
        .expect("HVG writes feature columns")
        .table()
        .clone();
    for block in stream.by_ref() {
        block.unwrap();
    }
    features
}

/// `cytoplex`'s column `name` as `f64` (NaN for null).
fn floats(features: &DataFrame, name: &str) -> Vec<f64> {
    let column = features
        .column(name)
        .unwrap()
        .cast(&DataType::Float64)
        .unwrap();
    column
        .f64()
        .unwrap()
        .iter()
        .map(|value| value.unwrap_or(f64::NAN))
        .collect()
}

/// Compare cytoplex's column with scanpy's: the worst difference of a statistic, relative
/// (absolute for the normalised columns, centred on 0: `absolute`), and the first
/// feature out of tolerance (`hvg.statistics`; `exact` columns must be equal, NaN equal to
/// NaN).
fn compare(cytoplex: &[f64], scanpy: &[f64], exact: bool, absolute: bool) -> (f64, Option<String>) {
    assert_eq!(cytoplex.len(), scanpy.len(), "length");
    let mut worst = 0.0_f64;
    let mut failure = None;
    for (feature, (&cytoplex, &scanpy)) in cytoplex.iter().zip(scanpy).enumerate() {
        if cytoplex.is_nan() && scanpy.is_nan() || cytoplex == scanpy {
            continue;
        }
        let scale = if absolute {
            1.0
        } else {
            scanpy.abs().max(f64::MIN_POSITIVE)
        };
        let error = (cytoplex - scanpy).abs() / scale;
        if (exact || error > tolerance("hvg.statistics")) && failure.is_none() {
            failure = Some(format!(
                "feature {feature}: cytoplex {cytoplex} vs scanpy {scanpy}"
            ));
        }
        worst = worst.max(error);
    }
    (worst, failure)
}

#[test]
fn highly_variable_genes_match_scanpy_on_fixtures() {
    let work = tempfile::tempdir().unwrap();
    let all = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let mut failures = Vec::new();
    for name in ["synthetic", "pbmc3k"] {
        let h5ad = work.path().join(format!("{name}.h5ad"));
        let reference = work.path().join(format!("{name}-reference"));
        std::fs::create_dir(&reference).unwrap();
        let Some((n_top_genes, min_cells, target_sum)) = write_fixture(name, &h5ad, &reference)
        else {
            eprintln!("skipped: anndata is not installed on this platform");
            return;
        };
        let store = work.path().join(format!("{name}.cpx"));
        let options = ConvertOptions {
            tiling: Tiling {
                cell_block_size: 256,
                feature_block_size: 4096,
            },
            ..ConvertOptions::default()
        };
        convert(&h5ad, &store, &options).unwrap();
        let feature_ids: Vec<String> = std::fs::read_to_string(reference.join("genes.gene_id"))
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        let mut base = scan(&store);
        if min_cells > 0 {
            base = base.select_features(feature_ids.clone()).unwrap();
        }
        let batched = name == "synthetic";
        for flavor in [
            HvgFlavor::Seurat,
            HvgFlavor::CellRanger,
            HvgFlavor::SeuratV3,
        ] {
            for batch_key in [None, Some("batch")] {
                if batch_key.is_some() && !batched {
                    continue;
                }
                let label = match batch_key {
                    None => flavor.name().to_owned(),
                    Some(key) => format!("{}_by_{key}", flavor.name()),
                };
                let plan = hvg_plan(&base, flavor, n_top_genes, batch_key, target_sum);
                let columns: Vec<String> = hvg_columns(flavor, batch_key.is_some())
                    .into_iter()
                    .map(|column| column.name)
                    .collect();
                let features = run(&plan, &columns, 1, None);
                let ids = features
                    .column("feature_id")
                    .unwrap()
                    .str()
                    .unwrap()
                    .clone();
                assert!(
                    ids.iter()
                        .map(Option::unwrap)
                        .eq(feature_ids.iter().map(String::as_str)),
                    "{name} {label}: features"
                );
                let mut report = Vec::new();
                for column in &columns {
                    let file = reference.join(format!("{label}.{column}"));
                    let scanpy: Vec<f64> = match column.as_str() {
                        "highly_variable" | "highly_variable_intersection" => {
                            read_bytes::<1>(&file)
                                .into_iter()
                                .map(|[byte]| f64::from(byte))
                                .collect()
                        }
                        "highly_variable_nbatches" => read_bytes::<8>(&file)
                            .into_iter()
                            .map(|bytes| i64::from_le_bytes(bytes) as f64)
                            .collect(),
                        _ => read_f64(&file),
                    };
                    let exact = matches!(
                        column.as_str(),
                        "highly_variable"
                            | "highly_variable_intersection"
                            | "highly_variable_nbatches"
                            | "highly_variable_rank"
                    );
                    let mut cytoplex = floats(&features, column);
                    if column == "highly_variable_rank" {
                        let variances_norm =
                            read_f64(&reference.join(format!("{label}.variances_norm")));
                        cytoplex = untie_ranks(&cytoplex, &scanpy, &variances_norm);
                        if batch_key.is_some() {
                            // Ties inside one batch (equal normalised variance there, not
                            // overall) reach the median rank: within the widest such tie
                            // the feature is in, numpy's order is taken.
                            let span =
                                read_bytes::<8>(&reference.join("seurat_v3_by_batch.tie_span"));
                            for (feature, bytes) in span.into_iter().enumerate() {
                                let span = i64::from_le_bytes(bytes) as f64;
                                if (cytoplex[feature] - scanpy[feature]).abs() <= span {
                                    cytoplex[feature] = scanpy[feature];
                                }
                            }
                        }
                    }
                    let absolute = column.ends_with("_norm");
                    let (worst, failure) = compare(&cytoplex, &scanpy, exact, absolute);
                    if let Some(failure) = failure {
                        failures.push(format!("{name} {label} {column}: {failure}"));
                    }
                    if !exact {
                        report.push(format!("{column} {worst:.1e}"));
                    }
                }
                let flagged = floats(&features, "highly_variable")
                    .iter()
                    .filter(|&&flag| flag == 1.0)
                    .count();
                eprintln!(
                    "{name} {label}: {flagged} features flagged; worst difference: {}",
                    report.join(", ")
                );
                // R11: the same bits on all threads and at smaller blocks (small blocks
                // on synthetic only, pbmc3k's 2700 cells in 37-cell blocks is slow),
                // and streamed on every pass instead of held (task 5.12: seurat_v3).
                let reruns: &[(usize, Option<u64>, bool)] = if batched {
                    &[
                        (all, None, true),
                        (all, Some(37), true),
                        (4, Some(37), false),
                    ]
                } else {
                    &[(all, None, true), (1, None, false), (all, None, false)]
                };
                for &(threads, block_cells, hold) in reruns {
                    let other = run_holding(&plan, &columns, threads, block_cells, hold);
                    for column in &columns {
                        let bits = |frame: &DataFrame| -> Vec<u64> {
                            floats(frame, column)
                                .iter()
                                .map(|value| value.to_bits())
                                .collect()
                        };
                        assert_eq!(
                            bits(&features),
                            bits(&other),
                            "{name} {label} {column}: {threads} threads, blocks {block_cells:?}, held {hold}"
                        );
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "differences from scanpy:\n{}",
        failures.join("\n")
    );
}
