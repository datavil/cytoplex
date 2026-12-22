//! Task 6.5: `pca` in the executor, against the exact SVD of the centred matrix, on
//! stores written for the test (scanpy parity is `pca_parity.rs`).
//!
//! Checked: with fewer features than the Krylov basis can hold, the result is the exact
//! one (variances, ratios, loadings with scikit-learn's signs, embedding); with more,
//! the leading components of data with a spectral gap match it closely; `uint32`
//! counts are read as numbers; cell filters before the node select the embedding's rows;
//! components beyond the data's rank have zero variance and orthonormal loadings; too
//! few cells, too many components for the cells reaching the node, and a value that is
//! not finite are `CP-E215` (nothing panics). Task 6.14: `pca` over a feature set gives the
//! bits of a feature filter before it, with every feature kept and zero loadings outside
//! the set; an empty set, or one with fewer features than components, is `CP-E215`. Issue
//! #1: the products stop once the components have settled, so data without a gap between
//! its variances gets more of them (and the exact components) and clear data fewer, the
//! same number on any thread count; components that are rounding don't hold them up; a PCA
//! still moving at the pass limit gives its result and warns. Issue #29: a layer almost
//! without zeros that repeats one value per feature (as `scale` writes) gives the exact
//! PCA, with the same bits held or streamed, on any thread count and block size, and over a
//! feature set or its filter.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::sync::Arc;

use cytoplex_core::{BinaryOp, CellExpr, Expr, FeatureExpr, FeatureIds, Literal, Tiling};
use cytoplex_error::CytoplexError;
use cytoplex_exec::{ExecuteOptions, NodeStatistics, PcaStatistics, Pipeline, RunControl};
use cytoplex_plan::{
    Member, OptimizeOptions, Output, PCA_MAX_POWER_ITERATIONS, PhysicalOptions, Plan, physical_plan,
};
use cytoplex_store::{
    CellBlock, LayerSpec, LayerWriteOptions, StoreWriter, TableAxis, ValueDtype, open_atlas_schema,
    read_ids,
};
use faer::Mat;
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};

use crate::pca_parity::largest_angle;
use crate::tolerances::tolerance;

/// A small deterministic generator (memory/test_seed_isolation.md).
struct Lcg(u64);

impl Lcg {
    /// Uniform in `[0, 1)`.
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// `n_cells x n_features` dense values of rank `rank` plus `noise`, negative values set to 0
/// (sparse, as log data): scores times loadings with decaying scales.
pub(crate) fn data(
    n_cells: usize,
    n_features: usize,
    rank: usize,
    noise: f64,
    seed: u64,
) -> Vec<Vec<f32>> {
    let mut random = Lcg(seed);
    let scores: Vec<Vec<f64>> = (0..n_cells)
        .map(|_| (0..rank).map(|_| random.next() * 2.0 - 1.0).collect())
        .collect();
    let loadings: Vec<Vec<f64>> = (0..rank)
        .map(|component| {
            let scale = 4.0 / (1.0 + component as f64);
            (0..n_features)
                .map(|_| (random.next() * 2.0 - 1.0) * scale)
                .collect()
        })
        .collect();
    scores
        .iter()
        .map(|score| {
            (0..n_features)
                .map(|feature| {
                    let value: f64 = score
                        .iter()
                        .zip(&loadings)
                        .map(|(score, loading)| score * loading[feature])
                        .sum::<f64>()
                        + noise * (random.next() * 2.0 - 1.0);
                    value.max(0.0) as f32
                })
                .collect()
        })
        .collect()
}

/// Write `rows` as layer `values` (`float32`, or `uint32` rounded when `counts`) of a
/// store with cell column `score` = the cell's position and the boolean feature column
/// `selected` (false for every third feature, null for feature 1).
pub(crate) fn write_store(target: &Path, rows: &[Vec<f32>], counts: bool) {
    let n_features = rows[0].len();
    let feature_ids: Vec<String> = (0..n_features)
        .map(|feature| format!("G{feature}"))
        .collect();
    let cell_ids: Vec<String> = (0..rows.len()).map(|cell| format!("c{cell}")).collect();
    let scores: Vec<f64> = (0..rows.len()).map(|cell| cell as f64).collect();
    let selected: Vec<Option<bool>> = (0..n_features)
        .map(|feature| (feature != 1).then_some(feature % 3 != 0))
        .collect();
    let features = DataFrame::new(
        n_features,
        vec![
            Series::new("feature_id".into(), feature_ids).into_column(),
            Series::new("selected".into(), selected).into_column(),
        ],
    )
    .unwrap();
    let cells = DataFrame::new(
        rows.len(),
        vec![
            Series::new("cell_id".into(), cell_ids).into_column(),
            Series::new("score".into(), scores).into_column(),
        ],
    )
    .unwrap();
    let specs = [LayerSpec {
        name: "values".to_owned(),
        dtype: if counts {
            ValueDtype::U32
        } else {
            ValueDtype::F32
        },
        options: LayerWriteOptions::default(),
    }];
    let tiling = Tiling {
        cell_block_size: 32,
        feature_block_size: 64,
    };
    let mut writer = StoreWriter::create(target, &features, &specs, tiling, false).unwrap();
    let mut indptr = vec![0_u64];
    let (mut indices, mut data) = (Vec::new(), Vec::new());
    for row in rows {
        for (feature, &value) in row.iter().enumerate() {
            if value != 0.0 {
                indices.push(feature as u32);
                data.push(value);
            }
        }
        indptr.push(indices.len() as u64);
    }
    let block = if counts {
        let data = data.iter().map(|&value| value as u32).collect();
        CellBlock::from_u32(indptr, indices, data, n_features as u64).unwrap()
    } else {
        CellBlock::from_f32(indptr, indices, data, n_features as u64).unwrap()
    };
    writer.push(&[block]).unwrap();
    writer.finish(&cells, None).unwrap();
}

fn scan(store: &Path) -> Arc<Plan> {
    let schema = open_atlas_schema(store).unwrap();
    let feature_ids =
        FeatureIds::new(read_ids(store, TableAxis::Features, schema.n_features).unwrap());
    Plan::scan(store.display().to_string(), schema, feature_ids)
}

fn run(plan: &Arc<Plan>, threads: usize) -> Result<PcaStatistics, CytoplexError> {
    run_with(plan, threads, &RunControl::new())
}

fn run_with(
    plan: &Arc<Plan>,
    threads: usize,
    control: &RunControl,
) -> Result<PcaStatistics, CytoplexError> {
    run_on(plan, threads, control, PhysicalOptions::default())
}

fn run_on(
    plan: &Arc<Plan>,
    threads: usize,
    control: &RunControl,
    options: PhysicalOptions,
) -> Result<PcaStatistics, CytoplexError> {
    let output = Output::members(plan, [Member::Embedding("X_pca".to_owned())]).unwrap();
    let physical = physical_plan(std::slice::from_ref(&output), OptimizeOptions::ALL, options);
    let stream = Pipeline::new(&physical, 0).unwrap().run(
        ExecuteOptions::new(NonZeroUsize::new(threads).unwrap()).with_control(control.clone()),
    )?;
    Ok(stream
        .statistics()
        .iter()
        .find_map(|(_, statistics)| match statistics {
            NodeStatistics::Pca(pca) => Some((**pca).clone()),
            _ => None,
        })
        .expect("pca's statistics"))
}

/// The exact PCA of `rows` (as `f64`): variances, ratios, loadings (features x k,
/// row-major, scikit-learn's signs) and embedding (cells x k).
struct Exact {
    variance: Vec<f64>,
    ratio: Vec<f64>,
    loadings: Vec<f64>,
    embedding: Vec<f64>,
}

fn exact(rows: &[Vec<f32>], k: usize) -> Exact {
    let (n, features) = (rows.len(), rows[0].len());
    let means: Vec<f64> = (0..features)
        .map(|feature| rows.iter().map(|row| f64::from(row[feature])).sum::<f64>() / n as f64)
        .collect();
    let centred = Mat::from_fn(n, features, |cell, feature| {
        f64::from(rows[cell][feature]) - means[feature]
    });
    let svd = centred.thin_svd().unwrap();
    let singular = svd.S().column_vector();
    let total: f64 = (0..features)
        .map(|feature| {
            (0..n)
                .map(|cell| centred[(cell, feature)].powi(2))
                .sum::<f64>()
        })
        .sum::<f64>()
        / (n - 1) as f64;
    let variance: Vec<f64> = (0..k)
        .map(|component| singular[component].powi(2) / (n - 1) as f64)
        .collect();
    let mut loadings = vec![0.0; features * k];
    for component in 0..k {
        let v = svd.V().col(component);
        let mut largest = 0.0_f64;
        let mut sign = 1.0;
        for feature in 0..features {
            if v[feature].abs() > largest {
                largest = v[feature].abs();
                sign = v[feature].signum();
            }
        }
        for feature in 0..features {
            loadings[feature * k + component] = sign * v[feature];
        }
    }
    let mut embedding = vec![0.0; n * k];
    for cell in 0..n {
        for component in 0..k {
            embedding[cell * k + component] = (0..features)
                .map(|feature| centred[(cell, feature)] * loadings[feature * k + component])
                .sum();
        }
    }
    Exact {
        ratio: variance.iter().map(|value| value / total).collect(),
        variance,
        loadings,
        embedding,
    }
}

fn largest_difference(cytoplex: impl IntoIterator<Item = f64>, exact: &[f64]) -> f64 {
    let scale = exact.iter().map(|value| value.abs()).fold(0.0, f64::max);
    cytoplex
        .into_iter()
        .zip(exact)
        .map(|(cytoplex, exact)| (cytoplex - exact).abs())
        .fold(0.0, f64::max)
        / scale
}

fn relative(cytoplex: &[f64], exact: &[f64]) -> f64 {
    cytoplex
        .iter()
        .zip(exact)
        .map(|(cytoplex, exact)| (cytoplex - exact).abs() / exact.abs())
        .fold(0.0, f64::max)
}

/// Compare `pca` with the exact PCA of `rows`: variances to `tolerance` relative,
/// loadings and embedding to `tolerance` of their largest value (`float32`
/// rounding at least).
fn assert_exact(pca: &PcaStatistics, rows: &[Vec<f32>], k: usize, tolerance: f64, label: &str) {
    let exact = exact(rows, k);
    let variance = relative(pca.variance(), &exact.variance);
    let ratio = relative(pca.variance_ratio(), &exact.ratio);
    let loadings = largest_difference(
        pca.loadings().iter().map(|&v| f64::from(v)),
        &exact.loadings,
    );
    let embedding = largest_difference(
        pca.embedding().iter().map(|&v| f64::from(v)),
        &exact.embedding,
    );
    eprintln!(
        "{label}: variance {variance:.1e}, ratio {ratio:.1e}, loadings {loadings:.1e}, \
         embedding {embedding:.1e}"
    );
    assert!(
        variance <= tolerance && ratio <= tolerance,
        "{label}: {variance} {ratio}"
    );
    assert!(
        loadings <= tolerance.max(1e-6),
        "{label}: loadings {loadings}"
    );
    assert!(
        embedding <= tolerance.max(1e-6),
        "{label}: embedding {embedding}"
    );
}

#[test]
fn a_basis_spanning_every_feature_gives_the_exact_pca() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("small.cpx");
    let rows = data(300, 40, 6, 0.5, 1);
    write_store(&store, &rows, false);
    let pca = run(
        &scan(&store)
            .pca(Some("values"), "X_pca", 5, 0, None)
            .unwrap(),
        4,
    )
    .unwrap();
    assert_eq!(pca.cells(), (0..300).collect::<Vec<u64>>());
    assert_exact(&pca, &rows, 5, 1e-10, "40 features");
    // Every feature's mean.
    let first: f64 = rows.iter().map(|row| f64::from(row[0])).sum::<f64>() / 300.0;
    assert!((pca.means()[0] - first).abs() < 1e-12);
}

#[test]
fn a_sketched_basis_finds_the_leading_components() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("wide.cpx");
    // 600 features: the basis holds at most 13 x 30 = 390 directions.
    let rows = data(400, 600, 4, 0.2, 2);
    write_store(&store, &rows, false);
    let pca = run(
        &scan(&store)
            .pca(Some("values"), "X_pca", 3, 0, None)
            .unwrap(),
        2,
    )
    .unwrap();
    assert_exact(&pca, &rows, 3, 1e-8, "600 features");
}

#[test]
fn counts_are_read_as_numbers() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("counts.cpx");
    let rows: Vec<Vec<f32>> = data(200, 30, 3, 0.5, 3)
        .into_iter()
        .map(|row| row.into_iter().map(|value| (value * 3.0).round()).collect())
        .collect();
    write_store(&store, &rows, true);
    let pca = run(
        &scan(&store)
            .pca(Some("values"), "X_pca", 4, 0, None)
            .unwrap(),
        1,
    )
    .unwrap();
    assert_exact(&pca, &rows, 4, 1e-10, "uint32 counts");
}

#[test]
fn a_cell_filter_before_pca_selects_the_rows() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("filtered.cpx");
    let rows = data(300, 40, 5, 0.5, 4);
    write_store(&store, &rows, false);
    let keep = Expr::binary(CellExpr::column("score"), BinaryOp::Lt, Literal::Int(150)).unwrap();
    let plan = scan(&store)
        .filter_cells(&keep)
        .unwrap()
        .take_cells((0..150).step_by(2).map(|cell| format!("c{cell}")))
        .unwrap()
        .pca(Some("values"), "X_pca", 3, 0, None)
        .unwrap();
    let pca = run(&plan, 3).unwrap();
    let kept: Vec<u64> = (0..150).step_by(2).collect();
    assert_eq!(pca.cells(), kept);
    let kept_rows: Vec<Vec<f32>> = kept
        .iter()
        .map(|&cell| rows[cell as usize].clone())
        .collect();
    assert_exact(&pca, &kept_rows, 3, 1e-10, "filtered");
}

#[test]
fn components_beyond_the_rank_have_zero_variance() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("rank.cpx");
    // Rank 2 exactly: no noise, no negative values (shifted up).
    let rows: Vec<Vec<f32>> = (0..50)
        .map(|cell| {
            let (a, b) = (cell as f32 / 7.0, (cell % 5) as f32);
            (0..20)
                .map(|feature| 1.0 + a * (feature % 3) as f32 + b * (feature % 4) as f32)
                .collect()
        })
        .collect();
    write_store(&store, &rows, false);
    let pca = run(
        &scan(&store)
            .pca(Some("values"), "X_pca", 5, 0, None)
            .unwrap(),
        2,
    )
    .unwrap();
    let variance = pca.variance();
    assert!(variance[0] > 0.1 && variance[1] > 0.1, "{variance:?}");
    let total = variance[0] / pca.variance_ratio()[0];
    assert!(
        variance[2..].iter().all(|&value| value <= 1e-10 * total),
        "{variance:?}"
    );
    let ratios: f64 = pca.variance_ratio().iter().sum();
    assert!((ratios - 1.0).abs() < 1e-9, "{ratios}");
    // Orthonormal loadings, the zero-variance ones included.
    let loadings = pca.loadings();
    for left in 0..5 {
        for right in 0..5 {
            let dot: f64 = (0..20)
                .map(|feature| {
                    f64::from(loadings[feature * 5 + left])
                        * f64::from(loadings[feature * 5 + right])
                })
                .sum();
            let expected = if left == right { 1.0 } else { 0.0 };
            assert!((dot - expected).abs() < 1e-6, "{left} {right}: {dot}");
        }
    }
    assert!(
        pca.embedding()
            .iter()
            .skip(2)
            .step_by(5)
            .all(|value| value.abs() < 1e-3)
    );
    assert_eq!(
        run(
            &scan(&store)
                .pca(Some("values"), "X_pca", 5, 0, None)
                .unwrap(),
            1
        )
        .unwrap(),
        pca
    );
}

#[test]
fn too_few_cells_too_many_components_and_non_finite_values_are_refused() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("refused.cpx");
    let mut rows = data(40, 10, 3, 0.5, 5);
    write_store(&store, &rows, false);
    let below = |cells: i64| {
        scan(&store)
            .filter_cells(
                &Expr::binary(CellExpr::column("score"), BinaryOp::Lt, Literal::Int(cells))
                    .unwrap(),
            )
            .unwrap()
    };
    for (cells, components, problem) in [
        (0, 2, "0 cells reach pca"),
        (1, 1, "1 cell reaches pca"),
        (
            3,
            4,
            "3 cells and 10 features reach pca, so it has at most 3 components",
        ),
    ] {
        let plan = below(cells)
            .pca(Some("values"), "X_pca", components, 0, None)
            .unwrap();
        let error = run(&plan, 2).unwrap_err();
        assert_eq!(error.code(), "CP-E215", "{error}");
        assert!(error.to_string().contains(problem), "{error}");
    }
    // As many components as cells is fine.
    assert_eq!(
        run(
            &below(3).pca(Some("values"), "X_pca", 3, 0, None).unwrap(),
            1
        )
        .unwrap()
        .variance()
        .len(),
        3
    );
    // A NaN.
    rows[7][3] = f32::NAN;
    let store = work.path().join("nan.cpx");
    write_store(&store, &rows, false);
    let error = run(
        &scan(&store)
            .pca(Some("values"), "X_pca", 2, 0, None)
            .unwrap(),
        2,
    )
    .unwrap_err();
    assert_eq!(error.code(), "CP-E215", "{error}");
    assert!(
        error
            .to_string()
            .contains("feature 3 holds a value that is not finite"),
        "{error}"
    );
}

#[test]
fn large_means_are_centred_row_by_row() {
    // Bug-hunter: `X^T X Q - n mu mu^T Q` lost 1.7e-2 of the variance at means of 1e7.
    let work = tempfile::tempdir().unwrap();
    for offset in [1e6_f32, 1e7] {
        let store = work.path().join(format!("offset{offset}.cpx"));
        let rows: Vec<Vec<f32>> = data(200, 12, 3, 1.0, 6)
            .into_iter()
            .map(|row| row.into_iter().map(|value| value * 8.0 + offset).collect())
            .collect();
        write_store(&store, &rows, false);
        let pca = run(
            &scan(&store)
                .pca(Some("values"), "X_pca", 3, 0, None)
                .unwrap(),
            2,
        )
        .unwrap();
        assert_exact(&pca, &rows, 3, 1e-6, &format!("offset {offset}"));
    }
}

#[test]
fn equal_cells_have_no_variance() {
    // Bug-hunter: identical cells whose mean is not exact gave ratios of inf.
    let work = tempfile::tempdir().unwrap();
    for row in [[0.1_f32, 0.7, 3.3, 0.1, 0.1, 5.5], [2.0; 6]] {
        let store = work.path().join(format!("constant{}.cpx", row[0]));
        write_store(&store, &vec![row.to_vec(); 7], false);
        let pca = run(
            &scan(&store)
                .pca(Some("values"), "X_pca", 3, 0, None)
                .unwrap(),
            1,
        )
        .unwrap();
        assert_eq!(pca.variance(), [0.0; 3], "{row:?}");
        assert!(
            pca.variance_ratio().iter().all(|ratio| ratio.is_nan()),
            "{row:?}"
        );
        assert!(
            pca.embedding().iter().all(|value| value.abs() < 1e-6),
            "{row:?}"
        );
    }
}

/// Whether feature `feature` of a `write_store` store is in its `selected` set.
fn is_selected(feature: usize) -> bool {
    feature != 1 && !feature.is_multiple_of(3)
}

#[test]
fn a_feature_set_gives_the_bits_of_a_feature_filter_and_keeps_every_feature() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("feature_set.cpx");
    // More features in the set (199) than the Krylov basis holds (15 columns x 10), so the
    // result is sketched: any difference in the order of the sums would show.
    let rows = data(260, 300, 6, 0.5, 9);
    write_store(&store, &rows, false);
    let selected = FeatureExpr::column("selected");
    let keep = Expr::binary(CellExpr::column("score"), BinaryOp::Lt, Literal::Int(240)).unwrap();
    let base = scan(&store).filter_cells(&keep).unwrap();
    let masked = base
        .pca(Some("values"), "X_pca", 5, 3, Some(&selected))
        .unwrap();
    let filtered = base
        .filter_features(&selected)
        .unwrap()
        .pca(Some("values"), "X_pca", 5, 3, None)
        .unwrap();
    let expected = run(&filtered, 2).unwrap();
    let kept: Vec<u64> = (0..300)
        .filter(|&feature| is_selected(feature))
        .map(|feature| feature as u64)
        .collect();
    assert_eq!(expected.features(), kept);
    for threads in [1, 4] {
        let pca = run(&masked, threads).unwrap();
        assert_eq!(pca.cells(), expected.cells());
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        let bits64 = |values: &[f64]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(pca.embedding()), bits(expected.embedding()));
        assert_eq!(bits64(pca.variance()), bits64(expected.variance()));
        assert_eq!(
            bits64(pca.variance_ratio()),
            bits64(expected.variance_ratio())
        );
        assert_eq!(bits64(pca.means()), bits64(expected.means()));
        // Every feature keeps a loadings row: the filter's rows in the set, zeros outside.
        assert_eq!(pca.features(), (0..300).collect::<Vec<u64>>());
        assert_eq!(pca.loadings().len(), 300 * 5);
        let mut next = expected.loadings().chunks(5);
        for (feature, row) in pca.loadings().chunks(5).enumerate() {
            if is_selected(feature) {
                assert_eq!(bits(row), bits(next.next().unwrap()), "feature {feature}");
            } else {
                assert_eq!(row, [0.0; 5], "feature {feature}");
            }
        }
        assert!(next.next().is_none());
    }
    // And against the exact PCA of the set's columns (a spectral gap: close, not exact).
    let subset: Vec<Vec<f32>> = rows[..240]
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .filter(|(feature, _)| is_selected(*feature))
                .map(|(_, &value)| value)
                .collect()
        })
        .collect();
    let exact = exact(&subset, 5);
    assert!(relative(expected.variance(), &exact.variance) < 1e-6);
}

#[test]
fn a_feature_set_is_taken_over_the_features_present_at_the_node() {
    // A selection before the node reorders and drops features: the set follows the features
    // of the stream, and the loadings rows are theirs.
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("feature_set_order.cpx");
    let rows = data(120, 24, 4, 0.5, 10);
    write_store(&store, &rows, false);
    let order: Vec<usize> = (2..24).rev().collect();
    let selection = scan(&store)
        .select_features(order.iter().map(|feature| format!("G{feature}")))
        .unwrap();
    let selected = FeatureExpr::column("selected");
    let pca = run(
        &selection
            .pca(Some("values"), "X_pca", 3, 0, Some(&selected))
            .unwrap(),
        2,
    )
    .unwrap();
    assert_eq!(
        pca.features(),
        order
            .iter()
            .map(|&feature| feature as u64)
            .collect::<Vec<_>>()
    );
    let in_set: Vec<usize> = order
        .iter()
        .copied()
        .filter(|&feature| is_selected(feature))
        .collect();
    let subset: Vec<Vec<f32>> = rows
        .iter()
        .map(|row| in_set.iter().map(|&feature| row[feature]).collect())
        .collect();
    // 14 features: the basis spans them, so the result is exact.
    let exact = exact(&subset, 3);
    assert!(relative(pca.variance(), &exact.variance) < 1e-10);
    let mut expected = exact.loadings.chunks(3);
    for (&feature, row) in order.iter().zip(pca.loadings().chunks(3)) {
        if is_selected(feature) {
            let exact = expected.next().unwrap();
            for (cytoplex, exact) in row.iter().zip(exact) {
                assert!(
                    (f64::from(*cytoplex) - exact).abs() < 1e-6,
                    "feature {feature}"
                );
            }
        } else {
            assert_eq!(row, [0.0; 3], "feature {feature}");
        }
    }
}

#[test]
fn a_feature_set_with_too_few_features_is_refused() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("feature_set_small.cpx");
    write_store(&store, &data(40, 12, 3, 0.5, 11), false);
    // 7 of the 12 features are in the set: 8 components pass the plan's bound, not the run.
    let few = scan(&store)
        .pca(
            Some("values"),
            "X_pca",
            8,
            0,
            Some(&FeatureExpr::column("selected")),
        )
        .unwrap();
    let error = run(&few, 2).unwrap_err();
    assert_eq!(error.code(), "CP-E215");
    let message = error.to_string();
    assert!(
        message
            .contains("40 cells and 7 features (those of its feature set, `features`) reach pca"),
        "{message}"
    );
    // No feature in the set at all.
    let none = Expr::binary(
        FeatureExpr::column("feature_id"),
        BinaryOp::Eq,
        Literal::String("none".to_owned()),
    )
    .unwrap();
    let empty = scan(&store)
        .pca(Some("values"), "X_pca", 1, 0, Some(&none))
        .unwrap();
    let error = run(&empty, 1).unwrap_err();
    assert_eq!(error.code(), "CP-E215");
    assert!(
        error
            .to_string()
            .contains("the predicate is true for none of the features reaching pca"),
        "{error}"
    );
}

/// Issue #66: without a number of components, scanpy's default for the cells and features
/// that reach the step.
#[test]
fn the_default_number_of_components_follows_the_data() {
    let work = tempfile::tempdir().unwrap();
    let few_cells = |cells: usize| {
        let cells = Literal::Int(cells as i64);
        Expr::binary(CellExpr::column("score"), BinaryOp::Lt, cells).unwrap()
    };
    for (n_cells, n_features, kept, expected) in [
        (20, 30, 20, 19),
        (30, 20, 30, 19),
        (50, 70, 50, 49),
        (51, 70, 51, 50),
        // Known only in the run: the plan's bound is 50 components.
        (60, 70, 8, 7),
        (60, 70, 2, 1),
    ] {
        let label = format!("{kept} of {n_cells} cells, {n_features} features");
        let store = work
            .path()
            .join(format!("{n_cells}_{n_features}_{kept}.cpx"));
        let rows = data(n_cells, n_features, 3, 0.5, 11);
        write_store(&store, &rows, false);
        let plan = scan(&store)
            .filter_cells(&few_cells(kept))
            .unwrap()
            .pca(Some("values"), "X_pca", None, 0, None)
            .unwrap();
        let found = run(&plan, 2).unwrap();
        assert_eq!(found.n_components(), expected, "{label}");
        assert_exact(&found, &rows[..kept], expected, 1e-6, &label);
    }
    // 7 of the 12 features are in the set.
    let store = work.path().join("feature_set.cpx");
    write_store(&store, &data(40, 12, 3, 0.5, 11), false);
    let set = FeatureExpr::column("selected");
    let over_set = |components: Option<u64>| {
        let plan = scan(&store).pca(Some("values"), "X_pca", components, 0, Some(&set));
        run(&plan.unwrap(), 2).unwrap()
    };
    assert_eq!(over_set(None).n_components(), 6);
    assert_eq!(over_set(None).embedding(), over_set(Some(6)).embedding());
    // No components at all.
    for (cells, problem) in [(0, "0 cells reach pca"), (1, "1 cell reaches pca")] {
        let plan = scan(&store)
            .filter_cells(&few_cells(cells))
            .unwrap()
            .pca(Some("values"), "X_pca", None, 0, None)
            .unwrap();
        let error = run(&plan, 1).unwrap_err();
        assert_eq!(error.code(), "CP-E215", "{error}");
        assert!(error.to_string().contains(problem), "{error}");
    }
}

/// Issue #1: dense noise, whose variances fall without a gap (as scaled data's do).
/// Nine products missed its 10 components by 0.1 rad.
#[test]
fn components_without_a_gap_settle() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("noise.cpx");
    let mut random = Lcg(11);
    let rows: Vec<Vec<f32>> = (0..500)
        .map(|_| (0..700).map(|_| random.next() as f32).collect())
        .collect();
    write_store(&store, &rows, false);
    let plan = scan(&store)
        .pca(Some("values"), "X_pca", 10, 0, None)
        .unwrap();
    let pca = run(&plan, 4).unwrap();
    let exact = exact(&rows, 10);
    let variance = relative(pca.variance(), &exact.variance);
    let loadings: Vec<f64> = pca.loadings().iter().map(|&v| f64::from(v)).collect();
    let angle = largest_angle(&loadings, &exact.loadings, 10, 10);
    eprintln!(
        "noise: {} products, residual {:.1e}, variance {variance:.1e}, angle {angle:.1e}",
        pca.products(),
        pca.residual()
    );
    assert!(variance <= tolerance("pca.variance"), "{variance}");
    assert!(angle <= tolerance("pca.all_angle"), "{angle}");
    // It needed more products than the 9 of before, and stopped before the limit.
    assert!(pca.converged());
    assert!(
        (10..PCA_MAX_POWER_ITERATIONS).contains(&pca.products()),
        "{}",
        pca.products()
    );
    // It stops at the same product, with the same bits, on any thread count (R11).
    for threads in [1, 3] {
        assert_eq!(run(&plan, threads).unwrap(), pca, "{threads} threads");
    }
}

/// Clear components settle at the first check: no more passes than they need.
#[test]
fn clear_components_stop_at_the_first_check() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("clear.cpx");
    write_store(&store, &data(400, 600, 4, 0.2, 2), false);
    let plan = scan(&store)
        .pca(Some("values"), "X_pca", 3, 0, None)
        .unwrap();
    let pca = run(&plan, 2).unwrap();
    assert_eq!(pca.products(), 6);
    assert!(pca.converged());
}

/// Components beyond the data's rank are `float32` rounding, whose variances no number
/// of products settles relative to themselves: no reason to run to the limit or warn.
#[test]
fn rounding_beyond_the_rank_does_not_hold_the_passes() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("rounding.cpx");
    let mut random = Lcg(5);
    let factors: Vec<[f64; 3]> = (0..1100)
        .map(|_| [random.next(), random.next(), random.next()])
        .collect();
    let (cells, features) = factors.split_at(600);
    let rows: Vec<Vec<f32>> = cells
        .iter()
        .map(|cell| {
            features
                .iter()
                .map(|feature| (0..3).map(|at| cell[at] * feature[at]).sum::<f64>() as f32)
                .collect()
        })
        .collect();
    write_store(&store, &rows, false);
    let control = RunControl::new();
    let plan = scan(&store)
        .pca(Some("values"), "X_pca", 20, 0, None)
        .unwrap();
    let pca = run_with(&plan, 2, &control).unwrap();
    eprintln!(
        "rank 3: {} products, residual {:.1e}, variances {:?}",
        pca.products(),
        pca.residual(),
        pca.variance()
    );
    assert!(pca.converged());
    assert!(pca.products() <= 10, "{}", pca.products());
    assert!(control.take_warnings().is_empty());
    assert!(relative(&pca.variance()[..3], &exact(&rows, 3).variance) <= 1e-9);
}

/// Data too even for the pass limit gives its result, says how far it is, and warns.
#[test]
fn a_pca_at_the_pass_limit_warns() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("even.cpx");
    // One feature per cell, their squares evenly spread: 1,500 variances without a gap.
    let n = 1_500;
    let rows: Vec<Vec<f32>> = (0..n)
        .map(|cell| {
            let mut row = vec![0.0; n];
            row[cell] = (1.0 - 0.99 * cell as f32 / n as f32).sqrt();
            row
        })
        .collect();
    write_store(&store, &rows, false);
    let control = RunControl::new();
    let plan = scan(&store)
        .pca(Some("values"), "X_pca", 2, 0, None)
        .unwrap();
    let pca = run_with(&plan, 4, &control).unwrap();
    assert_eq!(pca.products(), PCA_MAX_POWER_ITERATIONS);
    assert!(!pca.converged());
    assert!(
        pca.residual() > 1e-4 && pca.residual() < 1e-2,
        "{}",
        pca.residual()
    );
    let warnings = control.take_warnings();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let expected =
        "pca(layer='values', n_components=2) did not converge in 32 passes over the data";
    assert!(warnings[0].starts_with(expected), "{warnings:?}");
    assert!(warnings[0].contains("above 1e-4"), "{warnings:?}");
}

/// `rows` z-scored feature by feature and clipped at 3, as `scale(max_value=3)` writes
/// them: every zero of a feature becomes the same value, not 0.
fn scaled(rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let n = rows.len() as f64;
    let mut out = rows.to_vec();
    for feature in 0..rows[0].len() {
        let mean = rows.iter().map(|row| f64::from(row[feature])).sum::<f64>() / n;
        let squares: f64 = rows
            .iter()
            .map(|row| (f64::from(row[feature]) - mean).powi(2))
            .sum();
        let deviation = (squares / (n - 1.0)).sqrt();
        for row in &mut out {
            row[feature] = ((f64::from(row[feature]) - mean) / deviation).clamp(-3.0, 3.0) as f32;
        }
    }
    out
}

/// The same bits held and streamed, on 1 and 3 threads, in whole and split blocks.
fn assert_same_on_every_path(plan: &Arc<Plan>, expected: &PcaStatistics, label: &str) {
    for hold_inputs in [true, false] {
        for (threads, block_cells) in [(1, None), (3, None), (3, Some(5))] {
            let options = PhysicalOptions {
                hold_inputs,
                max_block_cells: block_cells.and_then(NonZeroU64::new),
                ..PhysicalOptions::default()
            };
            let found = run_on(plan, threads, &RunControl::new(), options).unwrap();
            assert_eq!(
                &found, expected,
                "{label}: held {hold_inputs}, {threads} threads, blocks of {block_cells:?}"
            );
        }
    }
}

#[test]
fn a_scaled_layer_gives_the_exact_pca_on_every_path() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("scaled.cpx");
    let mut sparse = data(300, 130, 6, 0.1, 21);
    for (cell, row) in sparse.iter_mut().enumerate() {
        // About one value in eight is left, and feature 4 has no zero at all.
        for (feature, value) in row.iter_mut().enumerate() {
            if (cell * 7 + feature * 3) % 4 != 0 {
                *value = 0.0;
            }
        }
        row[4] = 1.0 + (cell as f32 * 0.37).sin();
    }
    let rows = scaled(&sparse);
    let zeros = rows.iter().flatten().filter(|&&value| value == 0.0).count();
    assert!(zeros < 300 * 130 / 50, "{zeros} zeros: not a filled layer");
    write_store(&store, &rows, false);
    let plan = scan(&store)
        .pca(Some("values"), "X_pca", 5, 0, None)
        .unwrap();
    let pca = run(&plan, 2).unwrap();
    assert!(pca.converged());
    let exact = exact(&rows, 5);
    assert!(relative(pca.variance(), &exact.variance) < 1e-6);
    assert!(relative(pca.variance_ratio(), &exact.ratio) < 1e-6);
    let loadings: Vec<f64> = pca.loadings().iter().map(|&v| f64::from(v)).collect();
    assert!(largest_angle(&loadings, &exact.loadings, 5, 5) < tolerance("pca.leading_angle"));
    let embedding = pca.embedding().iter().map(|&value| f64::from(value));
    assert!(largest_difference(embedding, &exact.embedding) < tolerance("pca.embedding"));
    // The means are the layer's own, whatever the passes subtract.
    for (feature, mean) in pca.means().iter().enumerate() {
        let sum: f64 = rows.iter().map(|row| f64::from(row[feature])).sum();
        assert!((mean - sum / 300.0).abs() < 1e-12, "feature {feature}");
    }
    assert_same_on_every_path(&plan, &pca, "scaled");

    // Cells filtered before the node: the first cells reaching it come from later blocks.
    let keep = Expr::binary(CellExpr::column("score"), BinaryOp::Gt, Literal::Int(101)).unwrap();
    let filtered = scan(&store)
        .filter_cells(&keep)
        .unwrap()
        .pca(Some("values"), "X_pca", 5, 0, None)
        .unwrap();
    let pca = run(&filtered, 2).unwrap();
    assert_eq!(pca.cells(), (102..300).collect::<Vec<u64>>());
    assert_same_on_every_path(&filtered, &pca, "filtered cells");

    // A feature set gives the bits of its filter here too.
    let selected = FeatureExpr::column("selected");
    let masked = scan(&store)
        .pca(Some("values"), "X_pca", 5, 0, Some(&selected))
        .unwrap();
    let kept = scan(&store)
        .filter_features(&selected)
        .unwrap()
        .pca(Some("values"), "X_pca", 5, 0, None)
        .unwrap();
    let (masked, kept) = (run(&masked, 3).unwrap(), run(&kept, 3).unwrap());
    assert_eq!(masked.embedding(), kept.embedding());
    assert_eq!(masked.variance(), kept.variance());
    assert_eq!(masked.variance_ratio(), kept.variance_ratio());
    assert_eq!(masked.means(), kept.means());
}

/// The first cells promise a filled layer and the rest break the promise: the zeros of the
/// later cells then differ from the baseline, and still count.
#[test]
fn a_layer_filled_only_at_its_start_is_read_right() {
    let work = tempfile::tempdir().unwrap();
    let store = work.path().join("start.cpx");
    let mut rows = data(260, 90, 4, 0.3, 5);
    for row in &mut rows[..70] {
        for value in row.iter_mut() {
            *value = if *value > 1.0 { *value } else { 2.5 };
        }
    }
    write_store(&store, &rows, false);
    let plan = scan(&store)
        .pca(Some("values"), "X_pca", 4, 0, None)
        .unwrap();
    let pca = run(&plan, 2).unwrap();
    let exact = exact(&rows, 4);
    assert!(relative(pca.variance(), &exact.variance) < 1e-6);
    assert!(relative(pca.variance_ratio(), &exact.ratio) < 1e-6);
    let embedding = pca.embedding().iter().map(|&value| f64::from(value));
    assert!(largest_difference(embedding, &exact.embedding) < tolerance("pca.embedding"));
    assert_same_on_every_path(&plan, &pca, "filled at its start");
}
