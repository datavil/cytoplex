//! Task 6.4: scale.
//!
//! Done when: matches scanpy; `estimate()` reports the dense size (that half is
//! `crates/cytoplex-plan/tests/it/estimate.rs`). The synthetic and pbmc3k fixtures (written as
//! `.h5ad` by `tests/fixtures`, converted here; skipped without anndata, exit code 77)
//! run the stored scanpy reference `scale` (`tests/fixtures/make_reference.py`): features
//! seen in at least `min_cells_per_gene` cells, `normalize_total(1e4) -> log1p`, the
//! `seurat` HVGs (`select_features` with the reference's features), then
//! `scale(zero_center=True, max_value=10)`; synthetic also `max_value=None` and
//! `zero_center=False`. scanpy runs live in the helper below, twice (the reference keeps the
//! matrix on synthetic only, for the first variant; it is then used instead of the live one):
//! - on cytoplex's input (scanpy's steps with a correctly rounded `log1p`, as cytoplex's, task
//!   6.2): the feature means and standard deviations to 1e-12 relative and every scaled
//!   value within 1 `float32` ulp (measured: identical bits everywhere);
//! - as the reference (numpy's `float32` `log1p`, 1 ulp off on some values,
//!   deviations.md): statistics to 1e-7 relative, values to 1e-5 absolute (measured
//!   on pbmc3k: 4.6e-9, 5.9e-7; 292 of 5.4M values differ).
//!
//! Centred, scanpy's `float64` values are rounded to `float32` (cytoplex's layer dtype,
//! deviations.md); not centred, scanpy's values are `float32` already.
//! Also the same bits at 1 and all threads and at blocks of 37 cells (R11).

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use cytoplex_core::{FeatureIds, Tiling};
use cytoplex_exec::{CellValues, ExecuteOptions, NodeStatistics, Pipeline, ScaleStatistics};
use cytoplex_plan::{Member, OptimizeOptions, Output, PhysicalOptions, Plan, physical_plan};
use cytoplex_store::{ConvertOptions, TableAxis, convert, open_atlas_schema, read_ids};

use crate::tolerances::tolerance;

/// Writes `load_fixture(name)` as `.h5ad`; the filtered feature IDs, the HVG feature IDs
/// and the reference's `mean`/`std` (`<f8`); scanpy's scaled matrix for each variant
/// `(zero_center, max_value)` as dense `<f8` (`scaled.<zero_center>.<max_value>`);
/// prints `min_cells_per_gene target_sum max_value`. Exits 77 without anndata.
const WRITE_FIXTURE: &str = "\
import sys
try:
    from fixtures.interop import to_anndata
except ImportError:
    sys.exit(77)
import json
import numpy as np
import scanpy as sc
from fixtures.make_reference import _filtered_counts, _hvg_genes
from fixtures.reference import load_reference
from fixtures.registry import load_fixture
name, h5ad, out = sys.argv[1:4]
to_anndata(load_fixture(name)).write_h5ad(h5ad)
manifest = json.load(open('fixtures/reference/manifest.json'))['references']
parameters = manifest[name + '/scale']['parameters']
target = manifest[name + '/normalize_log1p']['parameters']['target_sum']
reference = load_reference(name, 'scale')
open(f'{out}/filtered', 'w').write('\\n'.join(_filtered_counts(name).var_names.tolist()))
open(f'{out}/hvg', 'w').write('\\n'.join(reference['genes/gene_id'].tolist()))
np.asarray(reference['genes/mean'], dtype='<f8').tofile(f'{out}/mean')
np.asarray(reference['genes/std'], dtype='<f8').tofile(f'{out}/std')
max_value = parameters['max_value']
variants = [(True, max_value)]
if name == 'synthetic':
    variants += [(True, None), (False, max_value), (False, None)]
hvg = _hvg_genes(name)
# cytoplex's input: numpy's float32 log1p is 1 ulp off on some values, cytoplex's is correctly
# rounded (deviations.md, task 6.2); scanpy's scale on that input too.
log1p = sc.pp.log1p
def rounded_log1p(adata, **kwargs):
    adata.X.data = np.log1p(adata.X.data.astype(np.float64)).astype(np.float32)
from fixtures import make_reference
sc.pp.log1p = rounded_log1p
try:
    exact = make_reference._log_normalized(name)
finally:
    sc.pp.log1p = log1p
exact = exact[:, reference['genes/gene_id']].copy()
assert list(exact.var_names) == list(hvg.var_names)
for zero_center, clip in variants:
    for suffix, data in [('', hvg), ('.exact', exact)]:
        adata = data.copy()
        sc.pp.scale(adata, zero_center=zero_center, max_value=clip)
        x = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.asarray(adata.X)
        if suffix == '' and zero_center and clip == max_value and 'scaled' in reference:
            # numpy's float32 log1p rounds differently per platform: the stored matrix is
            # the reference (tests/fixtures/test_fixtures.py checks that scanpy regenerates it).
            x = reference['scaled']
        np.asarray(x, dtype='<f8').tofile(f'{out}/scaled.{zero_center}.{clip}{suffix}')
        if zero_center and clip == max_value:
            np.asarray(adata.var['mean'], dtype='<f8').tofile(f'{out}/mean{suffix}.live')
            np.asarray(adata.var['std'], dtype='<f8').tofile(f'{out}/std{suffix}.live')
print(parameters['min_cells_per_gene'], target, max_value)
";

/// Write fixture `name` to `h5ad` and its reference to `out`; its
/// `min_cells_per_gene`, `target_sum` and `max_value`, or `None` without anndata.
fn write_fixture(name: &str, h5ad: &Path, out: &Path) -> Option<(u64, f64, f64)> {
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

fn read_f64(path: &Path) -> Vec<f64> {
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

/// The scaled layer as dense rows (`n_cells x n_features`, row-major, cell order) and
/// the node's statistics.
fn run(
    plan: &Arc<Plan>,
    n_cells: usize,
    threads: usize,
    block_cells: Option<u64>,
) -> (Vec<f32>, ScaleStatistics) {
    let output = Output::members(plan, [Member::Layer("scaled".to_owned())]).unwrap();
    let options = PhysicalOptions {
        max_block_cells: block_cells.and_then(NonZeroU64::new),
        ..PhysicalOptions::default()
    };
    let physical = physical_plan(std::slice::from_ref(&output), OptimizeOptions::ALL, options);
    let mut stream = Pipeline::new(&physical, 0)
        .unwrap()
        .run(ExecuteOptions::new(NonZeroUsize::new(threads).unwrap()))
        .unwrap();
    let statistics = stream
        .statistics()
        .iter()
        .find_map(|(_, statistics)| match statistics {
            NodeStatistics::Scale(scale) => Some((**scale).clone()),
            _ => None,
        })
        .expect("scale's statistics");
    let n_features = statistics.means().len();
    let mut dense = vec![0.0_f32; n_cells * n_features];
    let mut row = 0;
    for block in stream.by_ref() {
        let block = block.unwrap();
        let layer = &block.layers["scaled"];
        let CellValues::F32(values) = layer.data() else {
            panic!("scale writes float32")
        };
        assert_eq!(layer.n_features() as usize, n_features);
        for range in layer.indptr().windows(2) {
            let range = range[0] as usize..range[1] as usize;
            for (&feature, &value) in layer.indices()[range.clone()].iter().zip(&values[range]) {
                dense[row * n_features + feature as usize] = value;
            }
            row += 1;
        }
    }
    assert_eq!(row, n_cells, "every cell streamed once");
    (dense, statistics)
}

/// The worst difference in `float32` ulps between cytoplex and scanpy (`f64`, rounded to
/// `float32` first), and how many values are bit-identical.
fn ulps(cytoplex: &[f32], scanpy: &[f64]) -> (u32, usize) {
    assert_eq!(cytoplex.len(), scanpy.len(), "length");
    let mut worst = 0;
    let mut identical = 0;
    for (&cytoplex, &scanpy) in cytoplex.iter().zip(scanpy) {
        let scanpy = scanpy as f32;
        if cytoplex.to_bits() == scanpy.to_bits() || cytoplex.is_nan() && scanpy.is_nan() {
            identical += 1;
            continue;
        }
        // Ordered integers: adjacent floats differ by 1, across zero too.
        let ordered = |value: f32| {
            let bits = value.to_bits() as i32;
            if bits < 0 { i32::MIN - bits } else { bits }
        };
        worst = worst.max(ordered(cytoplex).abs_diff(ordered(scanpy)));
    }
    (worst, identical)
}

fn relative(cytoplex: &[f64], scanpy: &[f64]) -> f64 {
    assert_eq!(cytoplex.len(), scanpy.len());
    cytoplex
        .iter()
        .zip(scanpy)
        .map(|(cytoplex, scanpy)| (cytoplex - scanpy).abs() / scanpy.abs().max(f64::MIN_POSITIVE))
        .fold(0.0, f64::max)
}

#[test]
fn scale_matches_scanpy_on_fixtures() {
    let work = tempfile::tempdir().unwrap();
    let all = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    for name in ["synthetic", "pbmc3k"] {
        let h5ad = work.path().join(format!("{name}.h5ad"));
        let reference = work.path().join(format!("{name}-reference"));
        std::fs::create_dir(&reference).unwrap();
        let Some((min_cells, target_sum, max_value)) = write_fixture(name, &h5ad, &reference)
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
        let n_cells = open_atlas_schema(&store).unwrap().n_cells as usize;
        let mut base = scan(&store);
        if min_cells > 0 {
            base = base
                .select_features(read_lines(&reference.join("filtered")))
                .unwrap();
        }
        let log1p = base
            .normalize_total(Some(target_sum), Some("counts"), "normalized")
            .unwrap()
            .log1p(Some("normalized"), "log1p")
            .unwrap()
            .select_features(read_lines(&reference.join("hvg")))
            .unwrap();
        let mut variants = vec![(true, Some(max_value))];
        if name == "synthetic" {
            variants.extend([(true, None), (false, Some(max_value)), (false, None)]);
        }
        for (zero_center, clip) in variants {
            let label = format!(
                "{name} zero_center={zero_center} max_value={}",
                clip.map_or("None".to_owned(), |clip| clip.to_string())
            );
            let plan = log1p
                .scale(Some("log1p"), "scaled", zero_center, clip)
                .unwrap();
            let (scaled, statistics) = run(&plan, n_cells, 1, None);
            let scanpy_label = format!(
                "scaled.{}.{}",
                if zero_center { "True" } else { "False" },
                clip.map_or("None".to_owned(), |clip| format!("{clip:.1}"))
            );
            // Against scanpy on cytoplex's input (correctly rounded log1p): the same values.
            let means = relative(
                statistics.means(),
                &read_f64(&reference.join("mean.exact.live")),
            );
            let stds = relative(
                statistics.standard_deviations(),
                &read_f64(&reference.join("std.exact.live")),
            );
            let bound = tolerance("scale.statistics_same_input");
            assert!(means <= bound && stds <= bound, "{label}: {means} {stds}");
            let scanpy = read_f64(&reference.join(format!("{scanpy_label}.exact")));
            let (worst, identical) = ulps(&scaled, &scanpy);
            eprintln!(
                "{label}, scanpy on cytoplex's log1p: means {means:.1e}, stds {stds:.1e} \
                 (relative); {identical} of {} values bit-identical, worst {worst} ulp",
                scaled.len()
            );
            assert!(
                f64::from(worst) <= tolerance("scale.values_same_input"),
                "{label}: {worst} ulp"
            );
            // Against the stored reference (numpy's log1p): 6.2's log1p deviation moves
            // the statistics by up to a few 1e-9 and a value by a few ulps.
            let means = relative(statistics.means(), &read_f64(&reference.join("mean")));
            let stds = relative(
                statistics.standard_deviations(),
                &read_f64(&reference.join("std")),
            );
            let scanpy = read_f64(&reference.join(&scanpy_label));
            let (worst, identical) = ulps(&scaled, &scanpy);
            let largest = scanpy
                .iter()
                .zip(&scaled)
                .map(|(scanpy, cytoplex)| (f64::from(*cytoplex) - scanpy).abs())
                .fold(0.0, f64::max);
            eprintln!(
                "{label}, scanpy reference: means {means:.1e}, stds {stds:.1e} (relative); \
                 {identical} of {} values bit-identical, worst {worst} ulp, {largest:.1e} absolute",
                scaled.len()
            );
            let bound = tolerance("scale.statistics");
            assert!(means <= bound && stds <= bound, "{label}: {means} {stds}");
            assert!(largest <= tolerance("scale.values"), "{label}: {largest}");
            if let Some(clip) = clip {
                let clip = clip as f32;
                let lower = if zero_center { -clip } else { f32::MIN };
                assert!(
                    scaled.iter().all(|&value| (lower..=clip).contains(&value)),
                    "{label}: clipped"
                );
            }
            for (threads, block_cells) in [(all, None), (all, Some(37))] {
                let (again, again_statistics) = run(&plan, n_cells, threads, block_cells);
                assert_eq!(again_statistics, statistics, "{label}: R11 statistics");
                assert!(
                    again
                        .iter()
                        .zip(&scaled)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{label}: R11 at {threads} threads, {block_cells:?} cells"
                );
            }
        }
    }
}
