//! Task 6.5: PCA.
//!
//! Done when: explained variance matches scanpy to 1e-3 and subspace angles are small
//! on fixtures. The synthetic and pbmc3k fixtures (written as `.h5ad` by
//! `tests/fixtures`, converted here; skipped without anndata, exit code 77) run the
//! stored scanpy reference `pca` (`tests/fixtures/make_reference.py`: features seen in at
//! least `min_cells_per_gene` cells, `normalize_total(1e4) -> log1p`, the `seurat`
//! HVGs, `pp.pca(n_comps, zero_center=True, svd_solver="arpack", random_state=0)` on
//! the sparse matrix, implicitly centred). cytoplex runs the same steps (`select_features`
//! with the reference's features) and `pca(n_components, seed=0)`.
//!
//! scanpy's own PCA moves by up to 1e-3 between platforms (arpack in `float32` on a
//! nearly flat spectrum, memory/fixture_references.md), so components are compared as
//! the plan says: every variance and variance ratio to 1e-3 relative, the subspaces of
//! the leading components by their largest principal angle, and each leading
//! component (loadings and embedding column, signs included: both follow
//! scikit-learn's `svd_flip` on the loadings) one by one.
//! Measured: synthetic (100 features, the basis spans them all) variances to 1.5e-6
//! relative, angles 4.3e-6 rad; pbmc3k variances and ratios to 1.3e-6 (the `float32`
//! reference's own precision), the first 10 components' span within 9.4e-6 rad and each
//! within 2.2e-5 of its column, all 50 within 1.7e-4 rad.
//! Also the same bits at 1 and all threads and at blocks of 37 cells (R11), the same
//! bits with the input held in memory or streamed on every pass (task 5.12), and
//! another seed changes the bits but not the result beyond the tolerances.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use cytoplex_core::{FeatureIds, Tiling};
use cytoplex_exec::{ExecuteOptions, NodeStatistics, PcaStatistics, Pipeline};
use cytoplex_plan::{Member, OptimizeOptions, Output, PhysicalOptions, Plan, physical_plan};
use cytoplex_store::{ConvertOptions, TableAxis, convert, open_atlas_schema, read_ids};
use faer::Mat;

use crate::tolerances::tolerance;

/// Writes `load_fixture(name)` as `.h5ad`; the filtered feature IDs, the HVG feature IDs
/// and the reference's arrays as `<f8` (`variance`, `variance_ratio`, `components` features
/// x k and `embedding` cells x k, row-major); prints `min_cells_per_gene target_sum
/// n_comps`. Exits 77 without anndata.
const WRITE_FIXTURE: &str = "\
import sys
try:
    from fixtures.interop import to_anndata
except ImportError:
    sys.exit(77)
import json
import numpy as np
from fixtures.make_reference import _filtered_counts
from fixtures.reference import load_reference
from fixtures.registry import load_fixture
name, h5ad, out = sys.argv[1:4]
to_anndata(load_fixture(name)).write_h5ad(h5ad)
manifest = json.load(open('fixtures/reference/manifest.json'))['references']
parameters = manifest[name + '/pca']['parameters']
target = manifest[name + '/normalize_log1p']['parameters']['target_sum']
reference = load_reference(name, 'pca')
open(f'{out}/filtered', 'w').write('\\n'.join(_filtered_counts(name).var_names.tolist()))
open(f'{out}/hvg', 'w').write('\\n'.join(reference['genes/gene_id'].tolist()))
for key in ['variance', 'variance_ratio', 'components', 'embedding']:
    np.asarray(reference[key], dtype='<f8').tofile(f'{out}/{key}')
print(parameters['min_cells_per_gene'], target, parameters['n_comps'])
";

/// Write fixture `name` to `h5ad` and its reference to `out`; its
/// `min_cells_per_gene`, `target_sum` and `n_comps`, or `None` without anndata.
pub(crate) fn write_fixture(name: &str, h5ad: &Path, out: &Path) -> Option<(u64, f64, u64)> {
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

pub(crate) fn read_f64(path: &Path) -> Vec<f64> {
    std::fs::read(path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect()
}

pub(crate) fn read_lines(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}

pub(crate) fn scan(store: &Path) -> Arc<Plan> {
    let schema = open_atlas_schema(store).unwrap();
    let feature_ids =
        FeatureIds::new(read_ids(store, TableAxis::Features, schema.n_features).unwrap());
    Plan::scan(store.display().to_string(), schema, feature_ids)
}

/// The PCA's statistics, and the cells the output stream gave; its input held in
/// memory (task 5.12, the default) or streamed on every pass.
fn run(plan: &Arc<Plan>, threads: usize, block_cells: Option<u64>) -> (PcaStatistics, usize) {
    run_holding(plan, threads, block_cells, true)
}

fn run_holding(
    plan: &Arc<Plan>,
    threads: usize,
    block_cells: Option<u64>,
    hold_inputs: bool,
) -> (PcaStatistics, usize) {
    let output = Output::members(plan, [Member::Embedding("X_pca".to_owned())]).unwrap();
    let options = PhysicalOptions {
        max_block_cells: block_cells.and_then(NonZeroU64::new),
        hold_inputs,
        ..PhysicalOptions::default()
    };
    let physical = physical_plan(std::slice::from_ref(&output), OptimizeOptions::ALL, options);
    let pca_node = physical.optimized().nodes().len() - 1;
    assert_eq!(physical.executions()[pca_node].holds_input(), hold_inputs);
    let mut stream = Pipeline::new(&physical, 0)
        .unwrap()
        .run(ExecuteOptions::new(NonZeroUsize::new(threads).unwrap()))
        .unwrap();
    let statistics = stream
        .statistics()
        .iter()
        .find_map(|(_, statistics)| match statistics {
            NodeStatistics::Pca(pca) => Some((**pca).clone()),
            _ => None,
        })
        .expect("pca's statistics");
    let streamed = stream
        .by_ref()
        .map(|block| block.unwrap().cells.len())
        .sum();
    (statistics, streamed)
}

pub(crate) fn relative(cytoplex: &[f64], scanpy: &[f64]) -> f64 {
    assert_eq!(cytoplex.len(), scanpy.len());
    cytoplex
        .iter()
        .zip(scanpy)
        .map(|(cytoplex, scanpy)| (cytoplex - scanpy).abs() / scanpy.abs())
        .fold(0.0, f64::max)
}

/// Column `column` of a row-major matrix with `width` columns.
pub(crate) fn column<T: Copy + Into<f64>>(values: &[T], width: usize, column: usize) -> Vec<f64> {
    values
        .iter()
        .skip(column)
        .step_by(width)
        .map(|&value| value.into())
        .collect()
}

/// The first `m` columns of a row-major `rows x width` matrix, orthonormalised.
fn leading(values: &[f64], width: usize, m: usize) -> Mat<f64> {
    let rows = values.len() / width;
    let matrix = Mat::from_fn(rows, m, |row, column| values[row * width + column]);
    matrix.qr().compute_thin_Q()
}

/// The largest principal angle (radians) between the spans of the first `m` loadings.
pub(crate) fn largest_angle(cytoplex: &[f64], scanpy: &[f64], width: usize, m: usize) -> f64 {
    let product = leading(cytoplex, width, m).transpose() * leading(scanpy, width, m);
    let singular = product.singular_values().unwrap();
    let smallest = singular.iter().copied().fold(f64::INFINITY, f64::min);
    smallest.min(1.0).acos()
}

/// The largest difference between two columns, relative to the larger of them.
pub(crate) fn column_difference(cytoplex: &[f64], scanpy: &[f64]) -> f64 {
    let scale = scanpy.iter().map(|value| value.abs()).fold(0.0, f64::max);
    cytoplex
        .iter()
        .zip(scanpy)
        .map(|(cytoplex, scanpy)| (cytoplex - scanpy).abs())
        .fold(0.0, f64::max)
        / scale
}

#[test]
fn pca_matches_scanpy_on_fixtures() {
    let work = tempfile::tempdir().unwrap();
    let all = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    // The leading components compared one by one and as a subspace: those with a gap
    // to the next variance (scanpy's own runs agree on them across platforms).
    for (name, compared) in [("synthetic", 3), ("pbmc3k", 10)] {
        let h5ad = work.path().join(format!("{name}.h5ad"));
        let reference = work.path().join(format!("{name}-reference"));
        std::fs::create_dir(&reference).unwrap();
        let Some((min_cells, target_sum, n_comps)) = write_fixture(name, &h5ad, &reference) else {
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
        let plan = log1p.pca(Some("log1p"), "X_pca", n_comps, 0, None).unwrap();
        let (pca, streamed) = run(&plan, 1, None);
        let k = n_comps as usize;
        let n_features = read_lines(&reference.join("hvg")).len();
        assert_eq!(
            streamed, n_cells,
            "{name}: the output stream carries every cell"
        );
        assert_eq!(pca.n_components(), k);
        assert_eq!(pca.cells().len(), n_cells);
        assert!(pca.cells().windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(pca.embedding().len(), n_cells * k);
        assert_eq!(pca.loadings().len(), n_features * k);

        let variance = relative(pca.variance(), &read_f64(&reference.join("variance")));
        let ratio = relative(
            pca.variance_ratio(),
            &read_f64(&reference.join("variance_ratio")),
        );
        let loadings: Vec<f64> = pca.loadings().iter().map(|&value| value.into()).collect();
        let components = read_f64(&reference.join("components"));
        let embedding = read_f64(&reference.join("embedding"));
        let angle = largest_angle(&loadings, &components, k, compared);
        let angle_all = largest_angle(&loadings, &components, k, k);
        let mut worst_loading: f64 = 0.0;
        let mut worst_embedding: f64 = 0.0;
        for component in 0..compared {
            worst_loading = worst_loading.max(column_difference(
                &column(&loadings, k, component),
                &column(&components, k, component),
            ));
            worst_embedding = worst_embedding.max(column_difference(
                &column(pca.embedding(), k, component),
                &column(&embedding, k, component),
            ));
        }
        eprintln!(
            "{name}: {k} components; variance {variance:.1e}, variance ratio {ratio:.1e} \
             (relative, worst); largest angle {angle:.1e} rad over the first {compared}, \
             {angle_all:.1e} over all {k}; first {compared} one by one: loadings \
             {worst_loading:.1e}, embedding {worst_embedding:.1e} (relative to the column)"
        );
        assert!(
            variance <= tolerance("pca.variance") && ratio <= tolerance("pca.variance"),
            "{name}: {variance} {ratio}"
        );
        assert!(
            angle <= tolerance("pca.leading_angle"),
            "{name}: angle {angle}"
        );
        // The trailing components sit in a nearly flat spectrum (where scanpy moves by
        // 1e-3 between platforms): their span still agrees, more loosely.
        assert!(
            angle_all <= tolerance("pca.all_angle"),
            "{name}: angle over all {angle_all}"
        );
        assert!(
            worst_loading <= tolerance("pca.loadings"),
            "{name}: loadings {worst_loading}"
        );
        assert!(
            worst_embedding <= tolerance("pca.embedding"),
            "{name}: embedding {worst_embedding}"
        );

        for (threads, block_cells) in [(all, None), (all, Some(37))] {
            let (again, _) = run(&plan, threads, block_cells);
            assert_eq!(
                again, pca,
                "{name}: R11 at {threads} threads, {block_cells:?} cells"
            );
        }
        // Task 5.12: the held input gives the streamed path's bits, at 1, 4 and all
        // threads and with split cell blocks.
        for (threads, block_cells) in [(1, None), (4, None), (all, None), (4, Some(37))] {
            let (streamed, _) = run_holding(&plan, threads, block_cells, false);
            assert_eq!(
                streamed, pca,
                "{name}: held vs streamed at {threads} threads, {block_cells:?} cells"
            );
        }
        let (other, _) = run(
            &log1p.pca(Some("log1p"), "X_pca", n_comps, 1, None).unwrap(),
            1,
            None,
        );
        // synthetic's 100 features: the basis spans them all, so the result is exact and
        // the seed changes nothing; pbmc3k's 2,000 are sketched.
        if name == "pbmc3k" {
            assert_ne!(
                other.embedding(),
                pca.embedding(),
                "{name}: the seed is used"
            );
        }
        assert!(
            relative(other.variance(), pca.variance()) <= tolerance("pca.other_seed"),
            "{name}: another seed"
        );
    }
}
