//! Task 4.1 Done when: every node has an output-schema function with unit tests.
//!
//! One section per node: its output schema (members, columns, exact sizes and bounds),
//! the axis it changes, per-cell or cross-cell, its `explain` line and its build-time
//! errors. Then what the cached node state feeds: removed features, stale columns after a
//! cell filter or a layer rewrite, symbols after a selection, node IDs, long chains.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::Instant;

use cytoplex_core::{
    Axis, BinaryOp, CellExpr, ColumnDtype, ColumnSchema, FeatureExpr, FeatureIds, FloatDtype,
    LayerDtype, Literal, NullTest,
};
use cytoplex_plan::{
    AmbientRna, AnnotateCellTypes, CellCycle, CellScope, CellTypeModel, CellTypeScores, ClrPer,
    Cluster, ClusterMethod, CountTarget, CrossCellOp, Diffmap, Dpt, Dsb, ElementwiseOp,
    GeneSetMethod, HvgFlavor, Lsi, Metric, NeighborSearch, Neighbors, NodeId, PearsonResiduals,
    Plan, PlanSchema, SampleCells, SampleSize, ScoreGeneSets, ScoreGenes, Sink, SparseMember,
    Tfidf, Transform, Tsne, Umap, UmapInit, Velocity, VelocityMoments, WeightedNeighbors,
    column_dtype, hvg_columns,
};

const SCHEMA: &str = r#"{
  "n_cells": 4,
  "n_features": 3,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [
    {"name": "cell_id", "dtype": "String"},
    {"name": "n_features", "dtype": "UInt32", "lineage": {"layer": "counts", "node": "n3"}},
    {"name": "total", "dtype": "Float32", "lineage": {"layer": "log1p", "node": "n4"}},
    {"name": "batch", "dtype": "Enum", "n_categories": 2, "ordered": false},
    {"name": "score", "dtype": "Int32"}
  ]},
  "features": {"columns": [
    {"name": "feature_id", "dtype": "String"},
    {"name": "symbol", "dtype": "Enum", "n_categories": 2, "ordered": false},
    {"name": "highly_variable", "dtype": "Boolean"},
    {"name": "n_cells", "dtype": "UInt32", "lineage": {"layer": "counts", "node": "n5"}}
  ]},
  "layers": [
    {"name": "counts", "dtype": "uint32", "nnz": 7},
    {"name": "log1p", "dtype": "float32", "nnz": 7}
  ],
  "embeddings": [
    {"name": "X_pca", "axis": "cells", "width": 3, "dtype": "float32"},
    {"name": "PCs", "axis": "features", "width": 3, "dtype": "float32"}
  ],
  "graphs": [
    {"name": "connectivities", "axis": "cells", "dtype": "float32", "nnz": 6},
    {"name": "coexpression", "axis": "features", "dtype": "float32", "nnz": 2}
  ]
}"#;

/// A store of 4 cells and 3 features; features `G1` and `G2` share the symbol `TBCE`.
fn scan() -> Arc<Plan> {
    let feature_ids = FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned)).with_symbols([
        Some("TBCE".to_owned()),
        Some("TBCE".to_owned()),
        Some("CD3E".to_owned()),
    ]);
    Plan::scan(
        "pbmc.cpx",
        serde_json::from_str(SCHEMA).unwrap(),
        feature_ids,
    )
}

fn layered() -> Arc<Plan> {
    scan().with_default_layer("log1p").unwrap()
}

fn first_line(plan: &Plan) -> String {
    plan.to_string().lines().next().unwrap().to_owned()
}

fn hvg() -> FeatureExpr {
    FeatureExpr::column("highly_variable")
}

fn layer_nnz(schema: &PlanSchema, name: &str) -> Option<u64> {
    schema.nnz(&SparseMember::Layer(name.to_owned()))
}

fn graph_nnz(schema: &PlanSchema, name: &str) -> Option<u64> {
    schema.nnz(&SparseMember::Graph(name.to_owned()))
}

// --- Scan -----------------------------------------------------------------------

#[test]
fn scan_outputs_the_store_schema_with_exact_sizes() {
    let plan = scan();
    let schema = plan.output_schema();
    assert_eq!(*schema.atlas(), serde_json::from_str(SCHEMA).unwrap());
    assert_eq!((schema.n_cells(), schema.n_features()), (Some(4), Some(3)));
    assert_eq!(layer_nnz(schema, "counts"), Some(7));
    assert_eq!(graph_nnz(schema, "connectivities"), Some(6));
    assert_eq!(plan.changes_axis(), None);
    assert_eq!(plan.cell_scope(), CellScope::PerCell);
    assert_eq!(plan.id(), NodeId(0));
    assert_eq!(plan.to_string(), "SCAN \"pbmc.cpx\" (4 cells x 3 features)");
    assert_eq!(plan.features(), ["G1", "G2", "G3"]);
}

// --- WithDefaultLayer ----------------------------------------------------------

#[test]
fn with_default_layer_keeps_the_schema() {
    let plan = layered();
    assert_eq!(plan.output_schema(), scan().output_schema());
    assert_eq!(plan.default_layer(), Some("log1p"));
    assert_eq!(plan.changes_axis(), None);
    assert_eq!(plan.cell_scope(), CellScope::PerCell);
    assert_eq!(plan.id(), NodeId(1));
    assert_eq!(first_line(&plan), "WITH_DEFAULT_LAYER \"log1p\"");
    assert_eq!(
        scan().with_default_layer("raw").unwrap_err().code(),
        "CP-E109"
    );
}

// --- Filter ---------------------------------------------------------------------

#[test]
fn filter_cells_bounds_the_cell_axis() {
    let predicate =
        CellExpr::binary(CellExpr::column("score"), BinaryOp::Gt, Literal::Int(1)).unwrap();
    let plan = scan().filter_cells(&predicate).unwrap();
    let schema = plan.output_schema();
    assert_eq!(schema.n_cells(), None);
    assert_eq!(schema.atlas().n_cells, 4, "the bound stays the input's");
    assert_eq!(schema.n_features(), Some(3));
    assert_eq!(layer_nnz(schema, "counts"), None);
    assert_eq!(schema.atlas().layers[0].nnz, 7, "the bound stays");
    assert_eq!(
        graph_nnz(schema, "connectivities"),
        None,
        "a cell graph is filtered"
    );
    assert_eq!(
        graph_nnz(schema, "coexpression"),
        Some(2),
        "a feature graph is not"
    );
    assert_eq!(schema.atlas().cells, scan().schema().cells);
    assert_eq!(plan.changes_axis(), Some(Axis::Cells));
    assert_eq!(plan.cell_scope(), CellScope::PerCell);
    assert_eq!(first_line(&plan), "FILTER_CELLS cell_column('score') > 1");
    assert_eq!(plan.cell_axis_changed_by(), Some("filter_cells"));
    assert_eq!(plan.feature_axis_changed_by(), None);

    let numeric = scan().filter_cells(&CellExpr::column("score")).unwrap_err();
    assert_eq!(numeric.code(), "CP-E205");
    assert!(
        numeric
            .to_string()
            .contains("'filter_cells' needs a boolean cell expression")
    );
}

#[test]
fn filter_features_bounds_the_feature_axis_and_reads_data_across_cells() {
    let plan = scan().filter_features(&hvg()).unwrap();
    let schema = plan.output_schema();
    assert_eq!((schema.n_cells(), schema.n_features()), (Some(4), None));
    assert_eq!(graph_nnz(schema, "connectivities"), Some(6));
    assert_eq!(graph_nnz(schema, "coexpression"), None);
    assert_eq!(plan.changes_axis(), Some(Axis::Features));
    assert_eq!(plan.cell_scope(), CellScope::PerCell);
    assert!(
        plan.removed_features().is_empty(),
        "known only when the plan runs"
    );

    // A feature predicate on one cell's profile needs that cell before any feature.
    let profile = FeatureExpr::binary(
        FeatureExpr::cell_values(Some("counts".to_owned()), "AAAC-1"),
        BinaryOp::Gt,
        Literal::Int(0),
    )
    .unwrap();
    let by_profile = scan().filter_features(&profile).unwrap();
    assert_eq!(by_profile.cell_scope(), CellScope::CrossCell);
}

// --- SelectFeatures ----------------------------------------------------------------

#[test]
fn select_features_sets_the_features_exactly_and_removes_the_others() {
    let plan = scan()
        .select_features(["G3", "G1"].map(str::to_owned))
        .unwrap();
    let schema = plan.output_schema();
    assert_eq!(schema.n_features(), Some(2));
    assert_eq!(schema.atlas().n_features, 2);
    assert_eq!(layer_nnz(schema, "counts"), None);
    assert_eq!(plan.features(), ["G3", "G1"], "in the order given");
    assert_eq!(
        plan.removed_features().removed_by("G2"),
        Some("select_features")
    );
    assert_eq!(plan.removed_features().len(), 1);
    assert_eq!(plan.changes_axis(), Some(Axis::Features));
    assert_eq!(plan.cell_scope(), CellScope::PerCell);
    assert_eq!(plan.feature_axis_changed_by(), Some("select_features"));
    assert_eq!(first_line(&plan), "SELECT_FEATURES ['G3', 'G1']");

    // Reading a removed feature, or selecting it again, is CP-E203.
    let read = plan
        .resolve(&CellExpr::feature_values(Some("counts".to_owned()), "G2"))
        .unwrap_err();
    assert_eq!(read.code(), "CP-E203");
    assert_eq!(
        read.to_string(),
        "CP-E203: feature 'G2' was removed by 'select_features' earlier in the plan"
    );
    let again = plan.select_features(["G2".to_owned()]).unwrap_err();
    assert_eq!(again.code(), "CP-E203");
    // A second selection removes more, the first remover is kept.
    let narrower = plan.select_features(["G1".to_owned()]).unwrap();
    assert_eq!(
        narrower.removed_features().removed_by("G3"),
        Some("select_features")
    );
    assert_eq!(narrower.removed_features().len(), 2);
    assert_eq!(narrower.features(), ["G1"]);
}

#[test]
fn select_features_refuses_unknown_and_repeated_ids() {
    let unknown = scan().select_features(["G9".to_owned()]).unwrap_err();
    assert_eq!(unknown.code(), "CP-E210");
    assert!(unknown.to_string().contains("unknown feature 'G9'"));
    let repeated = scan()
        .select_features(["G1", "G1"].map(str::to_owned))
        .unwrap_err();
    assert_eq!(repeated.code(), "CP-E215");
    assert_eq!(
        repeated.to_string(),
        "CP-E215: select_features(..., feature_ids=[..., 'G1', ...]) is invalid: 'G1' is listed \
         more than once"
    );
    let many = scan().select_features(Vec::<String>::new()).unwrap();
    assert_eq!(many.output_schema().n_features(), Some(0));
}

#[test]
fn explain_lists_at_most_five_ids() {
    let mut schema: serde_json::Value = serde_json::from_str(SCHEMA).unwrap();
    schema["n_cells"] = 100.into();
    let big = Plan::scan(
        "big.cpx",
        serde_json::from_value(schema).unwrap(),
        FeatureIds::new(["G1".to_owned()]),
    );
    let ids: Vec<String> = (0..8).map(|i| format!("C{i}")).collect();
    let plan = big.take_cells(ids).unwrap();
    assert_eq!(
        first_line(&plan),
        "TAKE_CELLS ['C0', 'C1', 'C2', 'C3', 'C4', ... 3 more]"
    );
}

// --- TakeCells ------------------------------------------------------------------

#[test]
fn take_cells_sets_the_cells_exactly() {
    let plan = scan().take_cells(["c2", "c1"].map(str::to_owned)).unwrap();
    let schema = plan.output_schema();
    assert_eq!((schema.n_cells(), schema.n_features()), (Some(2), Some(3)));
    assert_eq!(schema.atlas().n_cells, 2);
    assert_eq!(graph_nnz(schema, "connectivities"), None);
    assert_eq!(graph_nnz(schema, "coexpression"), Some(2));
    assert_eq!(plan.changes_axis(), Some(Axis::Cells));
    assert_eq!(plan.cell_scope(), CellScope::PerCell);
    assert_eq!(plan.cell_axis_changed_by(), Some("take_cells"));
    assert_eq!(
        scan().take_cells([String::new()]).unwrap_err().code(),
        "CP-E210"
    );
    assert_eq!(
        scan()
            .take_cells(["a", "a"].map(str::to_owned))
            .unwrap_err()
            .code(),
        "CP-E215"
    );
}

// --- SampleCells (issue #86) -----------------------------------------------------

#[test]
fn sample_bounds_the_cells_left() {
    let cells = |size, by| {
        let plan = scan().sample(size, by, 4).unwrap();
        assert_eq!(plan.changes_axis(), Some(Axis::Cells));
        assert_eq!(plan.cell_scope(), CellScope::CrossCell);
        let schema = plan.output_schema();
        (schema.n_cells(), schema.atlas().n_cells)
    };
    let n_cells = scan().output_schema().atlas().n_cells;
    let half = n_cells / 2;
    assert_eq!(cells(SampleSize::Count(2), None), (Some(2), 2));
    assert_eq!(
        cells(SampleSize::Count(1_000), None),
        (Some(n_cells), n_cells)
    );
    assert_eq!(cells(SampleSize::Fraction(0.5), None), (Some(half), half));
    assert_eq!(cells(SampleSize::Count(2), Some("batch")), (None, n_cells));
    assert_eq!(
        cells(SampleSize::Fraction(0.5), Some("batch")),
        (None, half)
    );
    let line = |size, by| first_line(&scan().sample(size, by, 4).unwrap());
    assert_eq!(
        line(SampleSize::Count(2), Some("batch")),
        "SAMPLE n=2 by=\"batch\" seed=4"
    );
    assert_eq!(
        line(SampleSize::Fraction(0.5), None),
        "SAMPLE fraction=0.5 seed=4"
    );
}

#[test]
fn the_shares_of_the_groups_stay_below_the_bound() {
    // 0.7 of 10 and of 80 cells are 7 and 56, but 0.7 of 90 is 62.99999999999999.
    for (fraction, sizes) in [(0.7, [10, 80]), (0.35, [20, 160]), (0.82, [50, 100])] {
        let size = SampleSize::Fraction(fraction);
        let kept: u64 = sizes.into_iter().map(|cells| size.of(cells)).sum();
        let mut atlas = scan().output_schema().atlas().clone();
        atlas.n_cells = sizes.into_iter().sum();
        let input = PlanSchema::of_store(atlas);
        let node = SampleCells::new(size, Some("batch".to_owned()), 0);
        assert!(node.output_schema(&input).axis_len_bound(Axis::Cells) >= kept);
    }
}

#[test]
fn sample_refuses_what_is_no_number_or_share() {
    let code = |size, by| scan().sample(size, by, 0).unwrap_err().code();
    assert_eq!(code(SampleSize::Count(0), None), "CP-E215");
    for share in [0.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
        assert_eq!(code(SampleSize::Fraction(share), None), "CP-E215");
    }
    assert_eq!(code(SampleSize::Count(1), Some("missing")), "CP-E210");
}

#[test]
fn downsample_counts_writes_counts_and_is_per_cell_without_a_total() {
    let plan = |target| {
        scan()
            .downsample_counts(Some("counts"), "fewer", target, 9)
            .unwrap()
    };
    let layer = |plan: &Arc<Plan>| {
        let schema = plan.output_schema();
        assert_eq!(layer_nnz(schema, "fewer"), None, "a bound");
        let layer = schema.layer("fewer").unwrap();
        (layer.dtype, layer.nnz)
    };
    let per_cell = plan(CountTarget::PerCell(1_000));
    assert_eq!(per_cell.cell_scope(), CellScope::PerCell);
    assert_eq!(layer(&per_cell), (LayerDtype::Uint32, 7));
    assert_eq!(
        first_line(&per_cell),
        "DOWNSAMPLE_COUNTS \"counts\" -> \"fewer\" counts_per_cell=1000 seed=9"
    );
    let total = plan(CountTarget::Total(3));
    assert_eq!(total.cell_scope(), CellScope::CrossCell);
    assert_eq!(layer(&total), (LayerDtype::Uint32, 3));
    for target in [CountTarget::PerCell(0), CountTarget::Total(0)] {
        let refused = scan().downsample_counts(Some("counts"), "fewer", target, 0);
        assert_eq!(refused.unwrap_err().code(), "CP-E215");
    }
}

// --- MapElementwise -------------------------------------------------------------

#[test]
fn log1p_adds_a_float_layer_with_the_input_nnz() {
    let plan = scan().log1p(Some("counts"), "logged").unwrap();
    let schema = plan.output_schema();
    let layer = schema.layer("logged").unwrap();
    assert_eq!((layer.dtype, layer.nnz), (LayerDtype::Float32, 7));
    assert_eq!(layer_nnz(schema, "logged"), Some(7));
    assert_eq!(schema.atlas().layers.len(), 3);
    assert_eq!(plan.changes_axis(), None);
    assert_eq!(plan.cell_scope(), CellScope::PerCell);
    assert_eq!(first_line(&plan), "LOG1P \"counts\" -> \"logged\"");

    // After a filter the new layer's nnz is a bound too.
    let filtered = scan()
        .filter_cells(
            &CellExpr::column("batch")
                .null_test(NullTest::IsNull)
                .unwrap(),
        )
        .unwrap()
        .log1p(Some("counts"), "logged")
        .unwrap();
    assert_eq!(layer_nnz(filtered.output_schema(), "logged"), None);
}

#[test]
fn normalize_total_is_cross_cell_without_a_target() {
    let median = layered().normalize_total(None, None, "normalized").unwrap();
    assert_eq!(median.cell_scope(), CellScope::CrossCell);
    assert_eq!(
        first_line(&median),
        "NORMALIZE_TOTAL \"log1p\" -> \"normalized\" target_sum=median"
    );
    let fixed = scan()
        .normalize_total(Some(1e4), Some("counts"), "counts")
        .unwrap();
    assert_eq!(fixed.cell_scope(), CellScope::PerCell);
    let layer = fixed.output_schema().layer("counts").unwrap();
    assert_eq!(layer.dtype, LayerDtype::Float32, "replaced in place");
    assert_eq!(fixed.schema().layers[0].name, "counts");
    assert_eq!(fixed.schema().layers.len(), 2);

    assert_eq!(
        scan()
            .normalize_total(Some(0.0), Some("counts"), "x")
            .unwrap_err()
            .code(),
        "CP-E215"
    );
    assert_eq!(
        scan()
            .normalize_total(Some(f64::NAN), Some("counts"), "x")
            .unwrap_err()
            .code(),
        "CP-E215"
    );
    // Task 6.2: the target is used as a float32, so it must be a normal float32.
    for target_sum in [1e-50, 1e-40, 1e39, f64::MAX] {
        let error = scan()
            .normalize_total(Some(target_sum), Some("counts"), "x")
            .unwrap_err();
        assert_eq!(error.code(), "CP-E215", "{target_sum}");
        let message = error.to_string();
        assert!(message.contains("target_sum"), "{message}");
        assert!(message.contains("float32's normal range"), "{message}");
        assert!(error.hint().contains("1.1754944e-38"), "{}", error.hint());
    }
    for target_sum in [
        f64::from(f32::MIN_POSITIVE),
        1e-30,
        1e30,
        f64::from(f32::MAX),
    ] {
        assert!(
            scan()
                .normalize_total(Some(target_sum), Some("counts"), "x")
                .is_ok(),
            "{target_sum}"
        );
    }
    let no_default = scan().log1p(None, "x").unwrap_err();
    assert_eq!(no_default.code(), "CP-E211");
    assert!(no_default.to_string().contains("log1p(layer=None)"));
    assert_eq!(
        scan().log1p(Some("raw"), "x").unwrap_err().code(),
        "CP-E109"
    );
    assert_eq!(
        scan().log1p(Some("counts"), "").unwrap_err().code(),
        "CP-E215"
    );
}

// --- CrossCell ------------------------------------------------------------------

#[test]
fn scale_densifies_when_centred() {
    let centred = layered().scale(None, "scaled", true, Some(10.0)).unwrap();
    let schema = centred.output_schema();
    assert_eq!(
        schema.layer("scaled").unwrap().nnz,
        12,
        "4 cells x 3 features"
    );
    assert_eq!(
        layer_nnz(schema, "scaled"),
        None,
        "a bound: a value at the mean is 0"
    );
    assert_eq!(centred.cell_scope(), CellScope::CrossCell);
    assert_eq!(centred.changes_axis(), None);
    assert_eq!(
        first_line(&centred),
        "SCALE \"log1p\" -> \"scaled\" zero_center=true max_value=10"
    );
    let sparse = layered().scale(None, "scaled", false, None).unwrap();
    assert_eq!(layer_nnz(sparse.output_schema(), "scaled"), Some(7));
    let filtered = layered()
        .filter_features(&hvg())
        .unwrap()
        .scale(None, "scaled", true, None)
        .unwrap();
    assert_eq!(layer_nnz(filtered.output_schema(), "scaled"), None);
    assert_eq!(filtered.schema().layers[2].nnz, 12, "the bound");
    assert_eq!(
        layered()
            .scale(None, "s", true, Some(-1.0))
            .unwrap_err()
            .code(),
        "CP-E215"
    );
}

#[test]
fn pearson_residuals_are_a_dense_layer_of_a_null_model() {
    let plan = layered()
        .normalize_pearson_residuals(Some("counts"), "residuals", 100.0, None)
        .unwrap();
    let schema = plan.output_schema();
    assert_eq!(schema.layer("residuals").unwrap().nnz, 12, "4 x 3");
    assert_eq!(layer_nnz(schema, "residuals"), None, "a bound");
    assert_eq!(plan.cell_scope(), CellScope::CrossCell);
    assert_eq!(
        first_line(&plan),
        "NORMALIZE_PEARSON_RESIDUALS \"counts\" -> \"residuals\" theta=100"
    );
    let poisson = layered()
        .normalize_pearson_residuals(Some("counts"), "residuals", f64::INFINITY, Some(5.0))
        .unwrap();
    assert!(first_line(&poisson).ends_with("theta=inf clip=5"));

    let flavor = HvgFlavor::PearsonResiduals;
    let hvg = layered()
        .highly_variable_genes(Some("counts"), flavor, Some(2), Some("batch"))
        .unwrap();
    assert_eq!(
        first_line(&hvg),
        "HIGHLY_VARIABLE_GENES \"counts\" flavor=pearson_residuals n_top_genes=2 \
         batch_key=\"batch\" theta=100"
    );
    let names: Vec<String> = (hvg_columns(flavor, true).into_iter())
        .map(|column| column.name)
        .collect();
    assert_eq!(
        names,
        [
            "highly_variable",
            "highly_variable_rank",
            "means",
            "variances",
            "residual_variances",
            "highly_variable_nbatches",
            "highly_variable_intersection"
        ]
    );

    let mut refused = vec![
        // It ranks, so it needs a number.
        layered().highly_variable_genes(Some("counts"), flavor, None, None),
        // Another flavour takes no null model.
        layered().highly_variable_genes_of(
            None,
            HvgFlavor::Seurat,
            None,
            None,
            Some(PearsonResiduals::default()),
        ),
    ];
    for (theta, clip) in [
        (0.0, None),
        (-1.0, None),
        (f64::NAN, None),
        (100.0, Some(-1.0)),
        (100.0, Some(f64::NAN)),
    ] {
        refused.push(layered().normalize_pearson_residuals(None, "r", theta, clip));
    }
    for plan in refused {
        assert_eq!(plan.unwrap_err().code(), "CP-E215");
    }
}

#[test]
fn regress_out_is_a_dense_layer_of_numbers_or_one_column_of_categories() {
    let keys = |keys: &[&str]| -> Vec<String> { keys.iter().map(|&key| key.into()).collect() };
    let plan = layered()
        .regress_out(&keys(&["total", "score"]), None, "regressed")
        .unwrap();
    let schema = plan.output_schema();
    assert_eq!(schema.layer("regressed").unwrap().nnz, 12, "4 x 3");
    assert_eq!(layer_nnz(schema, "regressed"), None, "a bound");
    assert_eq!(plan.cell_scope(), CellScope::CrossCell);
    assert_eq!(
        first_line(&plan),
        "REGRESS_OUT \"log1p\" -> \"regressed\" keys=[\"total\", \"score\"]"
    );
    assert_eq!(plan.chain_layer(), Some("regressed"));
    layered().regress_out(&keys(&["batch"]), None, "r").unwrap();
    for refused in [
        &[][..],
        &["batch", "score"],
        &["score", "batch"],
        &["batch", "batch"],
        &["cell_id"],
    ] {
        let error = layered()
            .regress_out(&keys(refused), None, "r")
            .unwrap_err();
        assert_eq!(error.code(), "CP-E215", "{refused:?}");
    }
    let missing = layered().regress_out(&keys(&["missing"]), None, "r");
    assert_eq!(missing.unwrap_err().code(), "CP-E210");
}

#[test]
fn tfidf_is_as_sparse_as_its_input() {
    let plan = layered()
        .tfidf(Some("counts"), "tfidf", Tfidf::default())
        .unwrap();
    let schema = plan.output_schema();
    assert_eq!(
        schema.layer("tfidf").unwrap().nnz,
        schema.layer("counts").unwrap().nnz
    );
    assert_eq!(plan.cell_scope(), CellScope::CrossCell);
    assert_eq!(
        first_line(&plan),
        "TFIDF \"counts\" -> \"tfidf\" scale_factor=10000 log_tf=true log_idf=true \
         log_tfidf=false"
    );
    for scale_factor in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let weights = Tfidf {
            scale_factor,
            ..Tfidf::default()
        };
        let error = layered().tfidf(None, "tfidf", weights).unwrap_err();
        assert_eq!(error.code(), "CP-E215");
    }
}

#[test]
fn normalize_clr_is_as_sparse_as_its_input_and_per_cell_without_a_pass() {
    for (per, scope, name) in [
        (ClrPer::Cell, CellScope::PerCell, "cell"),
        (ClrPer::Feature, CellScope::CrossCell, "feature"),
    ] {
        let plan = layered().normalize_clr(Some("counts"), "clr", per).unwrap();
        let schema = plan.output_schema();
        let layer = schema.layer("clr").unwrap();
        assert_eq!(layer.dtype, LayerDtype::Float32);
        assert_eq!(layer.nnz, schema.layer("counts").unwrap().nnz);
        assert_eq!(plan.cell_scope(), scope);
        assert_eq!(
            first_line(&plan),
            format!("NORMALIZE_CLR \"counts\" -> \"clr\" per={name}")
        );
        // The steps after it read it.
        assert_eq!(plan.chain_layer(), Some("clr"));
        let missing = layered().normalize_clr(Some("missing"), "clr", per);
        assert_eq!(missing.unwrap_err().code(), "CP-E109");
    }
}

#[test]
fn normalize_dsb_is_dense_and_per_cell_without_denoising() {
    let feature_ids: Arc<[String]> = layered().features().into();
    let n = feature_ids.len();
    let dsb = |denoise, controls: usize| Dsb {
        feature_ids: Arc::clone(&feature_ids),
        means: vec![2.5; n].into(),
        stds: vec![0.5; n].into(),
        denoise,
        isotype_controls: feature_ids[..controls].into(),
    };
    for (denoise, scope) in [(false, CellScope::PerCell), (true, CellScope::CrossCell)] {
        let plan = layered()
            .normalize_dsb(Some("counts"), "dsb", dsb(denoise, 0))
            .unwrap();
        let schema = plan.output_schema();
        let layer = schema.layer("dsb").unwrap();
        assert_eq!(layer.dtype, LayerDtype::Float32);
        assert!(layer.nnz > schema.layer("counts").unwrap().nnz);
        assert_eq!(plan.cell_scope(), scope);
        assert_eq!(
            first_line(&plan),
            format!(
                "NORMALIZE_DSB \"counts\" -> \"dsb\" background={n} features denoise={denoise}"
            )
        );
        assert_eq!(plan.chain_layer(), Some("dsb"));
    }
    let refused = |params: Dsb| {
        let refused = layered().normalize_dsb(Some("counts"), "dsb", params);
        refused.unwrap_err()
    };
    let missing = layered().normalize_dsb(Some("missing"), "dsb", dsb(true, 0));
    assert_eq!(missing.unwrap_err().code(), "CP-E109");
    assert!(
        layered()
            .normalize_dsb(Some("counts"), "dsb", dsb(true, 2))
            .is_ok()
    );
    assert_eq!(refused(dsb(false, 1)).code(), "CP-E215");
    let short = Dsb {
        means: vec![2.5; n - 1].into(),
        ..dsb(true, 0)
    };
    assert_eq!(refused(short).code(), "CP-E215");
    let constant = Dsb {
        stds: vec![0.0; n].into(),
        ..dsb(true, 0)
    };
    let text = refused(constant).to_string();
    assert!(text.contains("no background variation"), "{text}");
    let unknown = Dsb {
        isotype_controls: vec!["nothing".to_owned()].into(),
        ..dsb(true, 0)
    };
    assert_eq!(refused(unknown).code(), "CP-E210");
}

#[test]
fn lsi_leaves_the_first_component_out_if_asked() {
    let output = Lsi {
        scale_embeddings: true,
        drop_first: true,
    };
    let plan = layered().lsi(None, "X_lsi", Some(3), 0, output).unwrap();
    let schema = plan.output_schema();
    let cells = schema.embedding("X_lsi").unwrap();
    assert_eq!((cells.axis, cells.width), (Axis::Cells, 2));
    let loadings = schema.embedding("X_lsi_loadings").unwrap();
    assert_eq!((loadings.axis, loadings.width), (Axis::Features, 2));
    assert_eq!(plan.cell_scope(), CellScope::CrossCell);
    for n_components in [0, 1, 4] {
        let error = layered()
            .lsi(None, "X_lsi", Some(n_components), 0, output)
            .unwrap_err();
        assert_eq!(error.code(), "CP-E215");
    }
}

#[test]
fn highly_variable_genes_adds_the_flavours_columns() {
    let plan = layered()
        .highly_variable_genes(None, HvgFlavor::Seurat, Some(2), None)
        .unwrap();
    let names: Vec<&str> = plan
        .schema()
        .features
        .columns
        .iter()
        .map(|column| column.name.as_str())
        .collect();
    assert_eq!(
        names,
        [
            "feature_id",
            "symbol",
            "highly_variable",
            "n_cells",
            "means",
            "dispersions",
            "dispersions_norm"
        ],
        "highly_variable is replaced in place, the others appended"
    );
    let replaced = plan
        .output_schema()
        .column(Axis::Features, "highly_variable")
        .unwrap();
    assert_eq!(
        *replaced,
        ColumnSchema::new("highly_variable", ColumnDtype::Boolean).computed_from_cells()
    );
    assert_eq!(plan.cell_scope(), CellScope::CrossCell);
    assert_eq!(plan.changes_axis(), None);
    assert_eq!(plan.output_schema().n_features(), Some(3));
    assert_eq!(
        first_line(&plan),
        "HIGHLY_VARIABLE_GENES \"log1p\" flavor=seurat n_top_genes=2"
    );

    let batched = layered()
        .highly_variable_genes(Some("counts"), HvgFlavor::SeuratV3, Some(2), Some("batch"))
        .unwrap();
    let column = batched
        .output_schema()
        .column(Axis::Features, "highly_variable_nbatches")
        .unwrap();
    assert_eq!(column.dtype, ColumnDtype::Int64);
    assert!(
        batched
            .output_schema()
            .column(Axis::Features, "highly_variable_intersection")
            .is_none()
    );
    assert_eq!(
        hvg_columns(HvgFlavor::CellRanger, true)
            .iter()
            .map(|column| column.name.as_str())
            .collect::<Vec<_>>(),
        [
            "highly_variable",
            "means",
            "dispersions",
            "dispersions_norm",
            "highly_variable_nbatches",
            "highly_variable_intersection"
        ]
    );
    assert_eq!(
        hvg_columns(HvgFlavor::SeuratV3, false)
            .iter()
            .map(|column| column.name.as_str())
            .collect::<Vec<_>>(),
        [
            "highly_variable",
            "highly_variable_rank",
            "means",
            "variances",
            "variances_norm"
        ]
    );

    let unknown = layered()
        .highly_variable_genes(None, HvgFlavor::Seurat, None, Some("donor"))
        .unwrap_err();
    assert_eq!(unknown.code(), "CP-E210");
    let zero = layered()
        .highly_variable_genes(None, HvgFlavor::Seurat, Some(0), None)
        .unwrap_err();
    assert_eq!(zero.code(), "CP-E215");
}

#[test]
fn gene_scores_add_cell_columns() {
    let names = |plan: &Arc<Plan>| {
        let columns = &plan.output_schema().table(Axis::Cells).columns;
        columns
            .iter()
            .map(|column| column.name.clone())
            .collect::<Vec<_>>()
    };
    let genes = ScoreGenes::new(vec!["G2".to_owned()]);
    // `score` is replaced in place, whatever its dtype was.
    let plan = layered().score_genes(None, genes.clone()).unwrap();
    assert_eq!(names(&plan), names(&layered()));
    assert_eq!(
        first_line(&plan),
        "SCORE_GENES \"log1p\" -> \"score\" gene_list=['G2'] ctrl_as_ref=true ctrl_size=50 \
         n_bins=25 seed=0"
    );

    // The cell cycle (issue #83): two scores and the phase, each under a name of its own.
    let cycle = |g2m_genes: &[&str], phase_into: &str| ScoreGenes {
        into: "s".to_owned(),
        cell_cycle: Some(CellCycle {
            g2m_genes: g2m_genes.iter().map(|gene| (*gene).to_owned()).collect(),
            g2m_into: "g2m".to_owned(),
            phase_into: phase_into.to_owned(),
        }),
        ..genes.clone()
    };
    let plan = layered()
        .score_genes(None, cycle(&["G1"], "phase"))
        .unwrap();
    assert!(names(&plan).ends_with(&["s", "g2m", "phase"].map(str::to_owned)));
    assert_eq!(
        first_line(&plan),
        "SCORE_GENES_CELL_CYCLE \"log1p\" -> \"s\", \"g2m\", \"phase\" s_genes=['G2'] \
         g2m_genes=['G1'] ctrl_as_ref=true ctrl_size=50 n_bins=25 seed=0"
    );
    for (refused, problem) in [
        (cycle(&[], "phase"), "g2m_genes"),
        (cycle(&["G1"], "s"), "into"),
        (cycle(&["G1"], "cell_id"), "into"),
    ] {
        let error = layered().score_genes(None, refused).unwrap_err();
        assert_eq!(error.code(), "CP-E215");
        let text = error.to_string();
        assert!(
            text.contains("score_genes_cell_cycle") && text.contains(problem),
            "{text}"
        );
    }

    let rows = [
        ("b", "G1", 1.0),
        ("a", "CD3E", 0.5),
        ("a", "none", 2.0),
        ("c", "none", 1.0),
    ]
    .map(|(set, target, weight)| (set.to_owned(), target.to_owned(), weight));
    // By ID only `G1` is a feature; by symbol only `CD3E` names one.
    let by_id = layered().gene_sets("m", &rows, false, 1).unwrap();
    assert_eq!(by_id.len(), 1);
    assert_eq!(
        (by_id[0].name.as_str(), &by_id[0].targets[..]),
        ("b", &["G1".to_owned()][..])
    );
    let sets = layered().gene_sets("m", &rows, true, 1).unwrap();
    assert_eq!(sets.len(), 1);
    assert_eq!(sets[0].targets, ["G3"]);
    assert_eq!(sets[0].weights, Some(vec![0.5]));
    let params = ScoreGeneSets {
        sets: sets.into(),
        method: GeneSetMethod::Aucell {
            n_up: None,
            seed: 7,
        },
        min_targets: 1,
        into: "tf".to_owned(),
    };
    let plan = layered().score_gene_sets(None, params.clone()).unwrap();
    assert_eq!(names(&plan).last().unwrap(), "tf_a");
    assert_eq!(
        first_line(&plan),
        "SCORE_GENE_SETS \"log1p\" -> \"tf_*\" sets=['a'] targets=1 method=aucell n_up=auto \
         seed=7 min_targets=1"
    );

    // Refused: a symbol of two features, too few targets, repeated names (a plan's JSON).
    let twice = [("a".to_owned(), "TBCE".to_owned(), 1.0)];
    for error in [
        layered().gene_sets("m", &twice, true, 1).unwrap_err(),
        layered().gene_sets("m", &rows, false, 2).unwrap_err(),
        layered()
            .score_gene_sets(
                None,
                ScoreGeneSets {
                    sets: vec![params.sets[0].clone(), params.sets[0].clone()].into(),
                    ..params
                },
            )
            .unwrap_err(),
        layered()
            .score_genes(None, ScoreGenes { n_bins: 1, ..genes })
            .unwrap_err(),
    ] {
        assert_eq!(error.code(), "CP-E215");
    }
    // The one symbol that is left names the other feature.
    let kept = layered().select_features(vec!["G2".to_owned()]).unwrap();
    let sets = kept.gene_sets("m", &twice, true, 1).unwrap();
    assert_eq!(sets[0].targets, ["G2"]);
}

#[test]
fn cell_types_are_labels_of_the_models_genes() {
    let model = |features: &[&str]| CellTypeModel {
        name: "m.pkl".to_owned(),
        cell_types: ["A", "B", "C"].map(str::to_owned).to_vec(),
        n_features: features.len() as u64,
        features: features.iter().map(|name| (*name).to_owned()).collect(),
        same_symbol: std::collections::BTreeMap::new(),
        means: (0..features.len()).map(|at| at as f64).collect(),
        scales: vec![1.0; features.len()],
        coefficients: (0..3 * features.len()).map(|at| at as f64).collect(),
        intercepts: vec![0.0; 3],
    };
    // `TBCE` is the symbol of two features: the first one counts.
    let found = layered()
        .cell_type_model(model(&["none", "CD3E", "TBCE"]), true)
        .unwrap();
    assert_eq!(found.features, ["G3", "G1"]);
    assert_eq!(found.n_features, 3);
    assert_eq!(found.same_symbol["G1"], ["G2"]);
    assert_eq!(found.means, [1.0, 2.0]);
    assert_eq!(found.coefficients, [1.0, 2.0, 4.0, 5.0, 7.0, 8.0]);
    // Once it is gone, the other one does, or when a filter on data drops it.
    let kept = layered().select_features(vec!["G2".to_owned()]).unwrap();
    let left = kept.cell_type_model(model(&["TBCE"]), true).unwrap();
    assert_eq!(left.features, ["G2"]);

    let params = AnnotateCellTypes {
        clusters: Some("batch".to_owned()),
        min_proportion: 0.25,
        scores: Some(CellTypeScores::Probability),
        ..AnnotateCellTypes::new(Arc::new(found.clone()))
    };
    let plan = layered().annotate_cell_types(None, params.clone()).unwrap();
    assert_eq!(
        first_line(&plan),
        "ANNOTATE_CELL_TYPES \"log1p\" -> \"predicted_labels\" model=\"m.pkl\" cell_types=3 \
         features=2/3 clusters=\"batch\" min_proportion=0.25 scores=probability"
    );
    let written: Vec<(String, String)> = params
        .columns()
        .into_iter()
        .map(|column| (column.name, column.dtype.name().to_owned()))
        .collect();
    let expected = [
        ("predicted_labels", "Enum"),
        ("majority_voting", "Enum"),
        ("conf_score", "Float64"),
        ("A", "Float64"),
        ("B", "Float64"),
        ("C", "Float64"),
    ];
    assert_eq!(
        written,
        expected.map(|(name, dtype)| (name.to_owned(), dtype.to_owned()))
    );

    // Refused: no gene of the plan, and parts that do not fit each other (a plan's JSON).
    let broken = CellTypeModel {
        means: vec![0.0],
        ..found
    };
    for error in [
        layered()
            .cell_type_model(model(&["CD3E"]), false)
            .unwrap_err(),
        layered()
            .cell_type_model(broken.clone(), false)
            .unwrap_err(),
        layered()
            .annotate_cell_types(None, AnnotateCellTypes::new(Arc::new(broken)))
            .unwrap_err(),
    ] {
        assert_eq!(error.code(), "CP-E215");
    }
}

#[test]
fn velocity_adds_layers_that_no_step_reads_by_default() {
    let plan = layered();
    let plan = (plan.normalize_total(Some(1e4), Some("counts"), "spliced"))
        .and_then(|plan| plan.normalize_total(Some(1e4), Some("counts"), "unspliced"))
        .unwrap();
    let moments = plan.velocity_moments(VelocityMoments::default()).unwrap();
    assert_eq!(
        first_line(&moments),
        "VELOCITY_MOMENTS \"spliced\", \"unspliced\" on \"connectivities\" -> \"Ms\", \"Mu\""
    );
    let velocity = moments.velocity(Velocity::default()).unwrap();
    let schema = velocity.output_schema();
    for name in ["Ms", "Mu", "velocity"] {
        assert_eq!(schema.layer(name).unwrap().dtype, LayerDtype::Float32);
    }
    for (name, dtype) in [
        ("velocity_gamma", ColumnDtype::Float64),
        ("velocity_r2", ColumnDtype::Float64),
        ("velocity_genes", ColumnDtype::Boolean),
    ] {
        assert_eq!(schema.column(Axis::Features, name).unwrap().dtype, dtype);
    }
    // The next step reads what it did before.
    let scaled =
        |plan: &Arc<Plan>| first_line(&plan.scale(None, "scaled", true, None).unwrap()).to_owned();
    assert_eq!(scaled(&velocity), scaled(&plan));
    // The missing layer is named, integer counts and one layer twice are refused.
    let with = |spliced: &str, unspliced: &str| {
        plan.velocity_moments(VelocityMoments {
            spliced: spliced.to_owned(),
            unspliced: unspliced.to_owned(),
            ..VelocityMoments::default()
        })
        .unwrap_err()
    };
    for (error, code, part) in [
        (with("exon", "unspliced"), "CP-E109", "exon"),
        (with("spliced", "intron"), "CP-E109", "intron"),
        (with("counts", "unspliced"), "CP-E215", "integer counts"),
        (with("spliced", "spliced"), "CP-E215", "same layer"),
    ] {
        assert_eq!(error.code(), code);
        assert!(error.to_string().contains(part), "{error}");
    }
}

#[test]
fn remove_ambient_adds_a_layer_and_a_cell_column() {
    let plan = layered();
    let params = AmbientRna {
        feature_ids: plan.features().to_vec().into(),
        ambient_counts: vec![2.0; plan.features().len()].into(),
        clusters: "cell_id".to_owned(),
        contamination: None,
        contamination_into: "rho".to_owned(),
    };
    let remove = |params: AmbientRna| plan.remove_ambient(Some("counts"), "corrected", params);
    let removed = remove(params.clone()).unwrap();
    let schema = removed.output_schema();
    let layer = schema.layer("corrected").unwrap();
    assert_eq!(layer.dtype, LayerDtype::Float32);
    assert_eq!(
        schema.column(Axis::Cells, "rho").unwrap().dtype,
        ColumnDtype::Float64
    );
    assert_eq!(
        first_line(&removed),
        format!(
            "REMOVE_AMBIENT \"counts\" -> \"corrected\" clusters=\"cell_id\" contamination=auto \
             -> \"rho\" profile={} features",
            plan.features().len()
        )
    );
    // Refused: a contamination that is no fraction, and profiles that are not of this plan.
    let ids = &params.feature_ids;
    let counts = |count: f64| vec![count; ids.len()].into();
    for wrong in [
        AmbientRna {
            contamination: Some(1.5),
            ..params.clone()
        },
        AmbientRna {
            contamination: Some(f64::NAN),
            ..params.clone()
        },
        AmbientRna {
            feature_ids: ids[1..].to_vec().into(),
            ..params.clone()
        },
        AmbientRna {
            feature_ids: ids[1..].to_vec().into(),
            ambient_counts: vec![1.0; ids.len() - 1].into(),
            ..params.clone()
        },
        AmbientRna {
            feature_ids: vec![ids[0].clone(); ids.len()].into(),
            ..params.clone()
        },
        AmbientRna {
            ambient_counts: counts(0.0),
            ..params.clone()
        },
        AmbientRna {
            ambient_counts: counts(-1.0),
            ..params.clone()
        },
        AmbientRna {
            ambient_counts: counts(f64::INFINITY),
            ..params.clone()
        },
        AmbientRna {
            contamination_into: String::new(),
            ..params.clone()
        },
    ] {
        assert_eq!(remove(wrong).unwrap_err().code(), "CP-E215");
    }
}

#[test]
fn pca_adds_a_cell_embedding_and_feature_loadings() {
    let plan = layered().pca(None, "X_pca", 2, 0, None).unwrap();
    let schema = plan.output_schema();
    let cells = schema.embedding("X_pca").unwrap();
    assert_eq!(
        (cells.axis, cells.width, cells.dtype),
        (Axis::Cells, 2, FloatDtype::Float32)
    );
    assert_eq!(
        schema.atlas().embeddings[0].name,
        "X_pca",
        "replaced in place"
    );
    let loadings = schema.embedding("X_pca_loadings").unwrap();
    assert_eq!((loadings.axis, loadings.width), (Axis::Features, 2));
    assert_eq!(schema.atlas().embeddings.len(), 3);
    assert_eq!(plan.cell_scope(), CellScope::CrossCell);
    assert_eq!(plan.changes_axis(), None);
    assert_eq!(
        first_line(&plan),
        "PCA \"log1p\" -> \"X_pca\" n_components=2 seed=0"
    );

    for n_components in [0, 4] {
        let error = layered()
            .pca(None, "X_pca", n_components, 0, None)
            .unwrap_err();
        assert_eq!(error.code(), "CP-E215");
    }
    assert!(
        layered()
            .pca(None, "X_pca", 4, 0, None)
            .unwrap_err()
            .to_string()
            .contains("the plan has at most 3 cells or features")
    );
    // The default: what 4 cells and 3 features allow (issue #66).
    let default = layered().pca(None, "X_pca", None, 0, None).unwrap();
    assert_eq!(default.output_schema().embedding("X_pca").unwrap().width, 2);
    assert_eq!(
        first_line(&default),
        "PCA \"log1p\" -> \"X_pca\" n_components=auto seed=0"
    );
    // The PCA's embedding is readable downstream (R6 against the new schema).
    let component = plan.resolve(&CellExpr::embedding("X_pca", 1)).unwrap();
    assert_eq!(component.to_string(), "cell_embedding('X_pca', 1)");
}

#[test]
fn pca_over_a_feature_set_keeps_every_feature() {
    // Task 6.14 (scanpy's `mask_var`): the set is a resolved boolean predicate on feature
    // columns; the node changes no axis and reads the columns of the predicate.
    let plan = layered().pca(None, "X_new", 2, 0, Some(&hvg())).unwrap();
    assert_eq!(plan.changes_axis(), None);
    assert_eq!(
        plan.output_schema().axis_len_bound(Axis::Features),
        layered().output_schema().axis_len_bound(Axis::Features)
    );
    assert_eq!(
        first_line(&plan),
        "PCA \"log1p\" -> \"X_new\" n_components=2 seed=0 features=feature_column('highly_variable')"
    );
    assert_ne!(*plan, *layered().pca(None, "X_new", 2, 0, None).unwrap());
    let Plan::CrossCell(node) = plan.as_ref() else {
        panic!("a cross-cell node");
    };
    assert!(matches!(
        node.params().op(),
        CrossCellOp::Pca {
            features: Some(_),
            ..
        }
    ));

    // Not boolean, or reading more than the feature table: CP-E205, naming the argument.
    let numeric = layered()
        .pca(None, "X_new", 2, 0, Some(&FeatureExpr::column("symbol")))
        .unwrap_err();
    assert_eq!(numeric.code(), "CP-E205");
    assert!(
        numeric.to_string().contains("pca(features=...)"),
        "{numeric}"
    );
    let profile = FeatureExpr::binary(
        FeatureExpr::cell_values(Some("counts".to_owned()), "AAAC-1"),
        BinaryOp::Gt,
        Literal::Int(0),
    )
    .unwrap();
    let matrix = layered()
        .pca(None, "X_new", 2, 0, Some(&profile))
        .unwrap_err();
    assert_eq!(matrix.code(), "CP-E205");
    assert!(
        matrix
            .to_string()
            .contains("reads matrix or embedding values"),
        "{matrix}"
    );
    // An unknown column is the resolver's error (R6: when the plan is built).
    let unknown = layered()
        .pca(None, "X_new", 2, 0, Some(&FeatureExpr::column("hvg")))
        .unwrap_err();
    assert_eq!(unknown.code(), "CP-E210");
}

#[test]
fn pca_auto_features_is_the_highly_variable_column_when_the_plan_has_it() {
    // Issue #73: `pca(features="auto")`, scanpy's default `mask_var`, resolved when the
    // step is built and passed to `pca` as if typed.
    // Present (stored here): the column, shown by `explain` as if typed.
    let auto = layered().pca_auto_features();
    assert_eq!(auto, Some(hvg()));
    let plan = layered().pca(None, "X_new", 2, 0, auto.as_ref()).unwrap();
    assert_eq!(
        first_line(&plan),
        "PCA \"log1p\" -> \"X_new\" n_components=2 seed=0 features=feature_column('highly_variable')"
    );
    assert_eq!(
        *plan,
        *layered().pca(None, "X_new", 2, 0, Some(&hvg())).unwrap()
    );
    // Explicitly every feature (`features=None`): no set, though the column exists.
    let every = layered().pca(None, "X_new", 2, 0, None).unwrap();
    assert_eq!(
        first_line(&every),
        "PCA \"log1p\" -> \"X_new\" n_components=2 seed=0"
    );
    // A predicate is kept as given.
    let given = FeatureExpr::column("symbol")
        .null_test(NullTest::IsNotNull)
        .unwrap();
    let only = layered().pca(None, "X_new", 2, 0, Some(&given)).unwrap();
    assert!(first_line(&only).ends_with("features=feature_column('symbol').is_not_null()"));

    // Absent: every feature; written by a `highly_variable_genes` step: the column.
    let mut schema: cytoplex_core::AtlasSchema = serde_json::from_str(SCHEMA).unwrap();
    schema
        .features
        .columns
        .retain(|column| column.name != "highly_variable");
    let feature_ids = FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned));
    let bare = Plan::scan("pbmc.cpx", schema, feature_ids);
    assert_eq!(bare.pca_auto_features(), None);
    let flagged = bare
        .highly_variable_genes(Some("log1p"), HvgFlavor::Seurat, Some(2), None)
        .unwrap();
    assert_eq!(flagged.pca_auto_features(), Some(hvg()));
}

// --- WithColumns ----------------------------------------------------------------

#[test]
fn with_cells_adds_and_replaces_columns_with_declared_dtypes() {
    let doubled =
        CellExpr::binary(CellExpr::column("score"), BinaryOp::Mul, Literal::Int(2)).unwrap();
    let ratio = CellExpr::binary(
        CellExpr::column("total"),
        BinaryOp::Div,
        Literal::Float(2.0),
    )
    .unwrap();
    let flag = CellExpr::binary(CellExpr::column("score"), BinaryOp::Gt, Literal::Int(1)).unwrap();
    let feature = CellExpr::feature_values(None, "G1");
    let plan = layered()
        .with_cells([
            ("score".to_owned(), doubled),
            ("ratio".to_owned(), ratio),
            ("flag".to_owned(), flag),
            ("g1".to_owned(), feature.clone()),
            ("batch_copy".to_owned(), CellExpr::column("batch")),
        ])
        .unwrap();
    let schema = plan.output_schema();
    let dtype = |name: &str| schema.column(Axis::Cells, name).unwrap().dtype;
    assert_eq!(dtype("score"), ColumnDtype::Int32, "an int literal adapts");
    assert_eq!(
        dtype("ratio"),
        ColumnDtype::Float32,
        "a float literal adapts"
    );
    assert_eq!(dtype("flag"), ColumnDtype::Boolean);
    assert_eq!(dtype("g1"), ColumnDtype::Float32, "log1p is float32");
    assert_eq!(
        dtype("batch_copy"),
        ColumnDtype::Enum {
            n_categories: Some(2),
            ordered: false
        }
    );
    assert_eq!(
        schema.atlas().cells.columns[4].name,
        "score",
        "replaced in place"
    );
    assert_eq!(schema.atlas().cells.columns.len(), 9);
    assert!(
        schema
            .atlas()
            .cells
            .columns
            .iter()
            .skip(5)
            .all(|c| c.lineage.is_none())
    );
    assert_eq!(plan.changes_axis(), None);
    assert_eq!(plan.cell_scope(), CellScope::PerCell);
    assert!(first_line(&plan).starts_with(
        "WITH_CELLS \"score\" = cell_column('score') * 2, \"ratio\" = cell_column('total') / 2.0"
    ));
    // The expressions are stored resolved (R6): the default layer is written in.
    let cytoplex_plan::Plan::WithColumns(node) = &*plan else {
        panic!("not a WithColumns node")
    };
    let cytoplex_plan::Columns::Cells(columns) = node.params().columns() else {
        panic!("not cell columns")
    };
    assert_eq!(columns[3].1.to_string(), "col('G1', layer='log1p')");
    // A column it writes is read like any other.
    assert_eq!(
        plan.resolve(&CellExpr::column("ratio"))
            .unwrap()
            .to_string(),
        "cell_column('ratio')"
    );
}

#[test]
fn with_columns_refuses_bad_names_and_reads_its_input_only() {
    let score = || CellExpr::column("score");
    // Reserved names are per table: a cell column may be called `symbol`.
    assert!(scan().with_cells([("symbol".to_owned(), score())]).is_ok());
    assert_eq!(
        scan()
            .with_features([("symbol".to_owned(), hvg())])
            .unwrap_err()
            .code(),
        "CP-E215"
    );
    for name in ["", "cell_id"] {
        let error = scan().with_cells([(name.to_owned(), score())]).unwrap_err();
        assert_eq!(error.code(), "CP-E215", "{name:?}");
    }
    let twice = scan()
        .with_cells([("a".to_owned(), score()), ("a".to_owned(), score())])
        .unwrap_err();
    assert!(twice.to_string().contains("'a' is written twice"));
    // Siblings are not visible to each other (Polars' with_columns).
    let sibling = scan()
        .with_cells([
            ("a".to_owned(), score()),
            ("b".to_owned(), CellExpr::column("a")),
        ])
        .unwrap_err();
    assert_eq!(sibling.code(), "CP-E210");
    assert_eq!(
        scan()
            .with_features([("feature_id".to_owned(), hvg())])
            .unwrap_err()
            .code(),
        "CP-E215"
    );
}

#[test]
fn with_features_is_cross_cell_when_it_reads_a_cell() {
    let plan = scan()
        .with_features([("hv".to_owned(), hvg().not().unwrap())])
        .unwrap();
    assert_eq!(
        first_line(&plan),
        "WITH_FEATURES \"hv\" = ~feature_column('highly_variable')"
    );
    assert_eq!(plan.cell_scope(), CellScope::PerCell);
    assert_eq!(
        plan.output_schema()
            .column(Axis::Features, "hv")
            .unwrap()
            .dtype,
        ColumnDtype::Boolean
    );
    let profile = scan()
        .with_features([(
            "first_cell".to_owned(),
            FeatureExpr::cell_values(Some("counts".to_owned()), "AAAC-1"),
        )])
        .unwrap();
    assert_eq!(profile.cell_scope(), CellScope::CrossCell);
    assert_eq!(
        profile
            .output_schema()
            .column(Axis::Features, "first_cell")
            .unwrap()
            .dtype,
        ColumnDtype::UInt32
    );
}

#[test]
fn column_dtype_follows_the_declared_rules() {
    let schema = scan().output_schema().clone();
    let cell = |expr: CellExpr| column_dtype(&schema, Axis::Cells, expr.node());
    let binary = |left: CellExpr, op, right: Literal| CellExpr::binary(left, op, right).unwrap();
    let column = CellExpr::column;
    assert_eq!(
        cell(binary(column("score"), BinaryOp::Add, Literal::Float(0.5))),
        ColumnDtype::Float64
    );
    assert_eq!(
        cell(binary(column("total"), BinaryOp::Add, Literal::Float(0.5))),
        ColumnDtype::Float32
    );
    assert_eq!(
        cell(binary(column("total"), BinaryOp::Div, Literal::Int(2))),
        ColumnDtype::Float32
    );
    assert_eq!(
        cell(binary(column("total"), BinaryOp::Div, Literal::Float(2.0))),
        ColumnDtype::Float32
    );
    assert_eq!(
        cell(binary(column("score"), BinaryOp::Div, Literal::Int(2))),
        ColumnDtype::Float64
    );
    let total_half = CellExpr::binary(column("total"), BinaryOp::Div, column("total")).unwrap();
    assert_eq!(cell(total_half), ColumnDtype::Float32);
    let mixed_ints =
        CellExpr::binary(column("score"), BinaryOp::Add, column("n_features")).unwrap();
    assert_eq!(cell(mixed_ints), ColumnDtype::Int64);
    let mixed = CellExpr::binary(column("score"), BinaryOp::Sub, column("total")).unwrap();
    assert_eq!(cell(mixed), ColumnDtype::Float64);
    assert_eq!(
        cell(column("batch").null_test(NullTest::IsNull).unwrap()),
        ColumnDtype::Boolean
    );
    assert_eq!(cell(CellExpr::embedding("X_pca", 0)), ColumnDtype::Float32);
}

// --- Neighbors ------------------------------------------------------------------

fn neighbors() -> Neighbors {
    Neighbors {
        embedding: "X_pca".to_owned(),
        n_components: Some(2),
        n_neighbors: 3,
        metric: Metric::Euclidean,
        search: NeighborSearch::Exact,
        seed: 0,
        key: None,
    }
}

#[test]
fn neighbors_adds_two_bounded_cell_graphs() {
    let plan = scan().neighbors(neighbors()).unwrap();
    let schema = plan.output_schema();
    let distances = schema.graph("distances").unwrap();
    assert_eq!(
        (distances.axis, distances.nnz),
        (Axis::Cells, 8),
        "4 cells x 2"
    );
    assert_eq!(schema.graph("connectivities").unwrap().nnz, 16);
    assert_eq!(
        schema.atlas().graphs[0].name,
        "connectivities",
        "replaced in place"
    );
    assert_eq!(graph_nnz(schema, "distances"), None);
    assert_eq!(graph_nnz(schema, "connectivities"), None);
    assert_eq!(graph_nnz(schema, "coexpression"), Some(2));
    assert_eq!(plan.cell_scope(), CellScope::CrossCell);
    assert_eq!(plan.changes_axis(), None);
    assert_eq!(
        first_line(&plan),
        "NEIGHBORS \"X_pca\"[:2] -> \"distances\", \"connectivities\" n_neighbors=3 \
         metric=Euclidean search=Exact seed=0"
    );
    let keyed = scan()
        .neighbors(Neighbors {
            key: Some("rna".to_owned()),
            ..neighbors()
        })
        .unwrap();
    assert!(keyed.output_schema().graph("rna_connectivities").is_some());
    assert!(keyed.output_schema().graph("rna_distances").is_some());
}

#[test]
fn neighbors_checks_the_embedding_and_its_parameters() {
    let feature_embedding = scan()
        .neighbors(Neighbors {
            embedding: "PCs".to_owned(),
            ..neighbors()
        })
        .unwrap_err();
    assert_eq!(feature_embedding.code(), "CP-E109");
    assert!(
        feature_embedding
            .to_string()
            .contains("no cell embedding named 'PCs'")
    );
    for bad in [
        Neighbors {
            n_neighbors: 1,
            ..neighbors()
        },
        Neighbors {
            n_components: Some(4),
            ..neighbors()
        },
        Neighbors {
            n_components: Some(0),
            ..neighbors()
        },
        Neighbors {
            key: Some(String::new()),
            ..neighbors()
        },
    ] {
        assert_eq!(scan().neighbors(bad).unwrap_err().code(), "CP-E215");
    }
    // An embedding made by the plan is found.
    let after_pca = layered()
        .pca(None, "X_new", 2, 1, None)
        .unwrap()
        .neighbors(Neighbors {
            embedding: "X_new".to_owned(),
            ..neighbors()
        });
    assert!(after_pca.is_ok());
}

// --- Cluster --------------------------------------------------------------------

fn leiden() -> Cluster {
    Cluster {
        restrict_to: None,
        n_iterations: None,
        method: ClusterMethod::Leiden,
        graph: "connectivities".to_owned(),
        resolution: 1.0,
        seed: 0,
        into: "leiden".to_owned(),
    }
}

#[test]
fn cluster_adds_a_label_column_without_a_category_count() {
    let plan = scan().cluster(leiden()).unwrap();
    let column = plan.output_schema().column(Axis::Cells, "leiden").unwrap();
    assert_eq!(*column, ColumnSchema::new("leiden", ColumnDtype::LABELS));
    assert_eq!(plan.cell_scope(), CellScope::CrossCell);
    assert_eq!(plan.changes_axis(), None);
    assert_eq!(
        first_line(&plan),
        "LEIDEN \"connectivities\" -> \"leiden\" resolution=1 seed=0"
    );
    let louvain = scan()
        .cluster(Cluster {
            method: ClusterMethod::Louvain,
            ..leiden()
        })
        .unwrap();
    assert_eq!(louvain.name(), "LOUVAIN");
    // Replacing a stored column drops its lineage: the plan computes it.
    let replaced = scan()
        .cluster(Cluster {
            into: "total".to_owned(),
            ..leiden()
        })
        .unwrap();
    assert!(replaced.resolve(&CellExpr::column("total")).is_ok());

    let missing = scan()
        .cluster(Cluster {
            graph: "coexpression".to_owned(),
            ..leiden()
        })
        .unwrap_err();
    assert_eq!(missing.code(), "CP-E109");
    for bad in [
        Cluster {
            resolution: 0.0,
            ..leiden()
        },
        Cluster {
            resolution: f64::INFINITY,
            ..leiden()
        },
        Cluster {
            into: String::new(),
            ..leiden()
        },
        Cluster {
            into: "cell_id".to_owned(),
            ..leiden()
        },
    ] {
        assert_eq!(scan().cluster(bad).unwrap_err().code(), "CP-E215");
    }
}

// --- Diffmap and Dpt (issue #41) -------------------------------------------------

#[test]
fn diffmap_adds_an_embedding_and_dpt_a_column() {
    let map = scan().diffmap(Diffmap::default()).unwrap();
    let embedding = map.output_schema().embedding("X_diffmap").unwrap();
    assert_eq!((embedding.axis, embedding.width), (Axis::Cells, 15));
    assert_eq!(embedding.dtype, FloatDtype::Float32);
    let plan = map.dpt(Dpt::new("c1")).unwrap();
    let column = plan
        .output_schema()
        .column(Axis::Cells, "dpt_pseudotime")
        .unwrap();
    assert_eq!(column.dtype, ColumnDtype::Float32);
    assert_eq!(
        plan.to_string().lines().next().unwrap(),
        "DPT \"X_diffmap\" on \"connectivities\" -> \"dpt_pseudotime\" root=\"c1\" \
         n_components=10"
    );
}

#[test]
fn diffmap_and_dpt_check_their_arguments() {
    for n_components in [0, 2, 101, u64::MAX] {
        let bad = Diffmap {
            n_components,
            ..Diffmap::default()
        };
        assert_eq!(scan().diffmap(bad).unwrap_err().code(), "CP-E215");
    }
    let bad = Diffmap {
        graph: "none".to_owned(),
        ..Diffmap::default()
    };
    assert_eq!(scan().diffmap(bad).unwrap_err().code(), "CP-E109");
    // Without a diffusion map.
    assert_eq!(scan().dpt(Dpt::new("c1")).unwrap_err().code(), "CP-E109");
    let map = scan().diffmap(Diffmap::default()).unwrap();
    assert_eq!(map.dpt(Dpt::new("")).unwrap_err().code(), "CP-E210");
    for n_components in [0, 16] {
        let bad = Dpt {
            n_components,
            ..Dpt::new("c1")
        };
        assert_eq!(map.dpt(bad).unwrap_err().code(), "CP-E215");
    }
    let bad = Dpt {
        into: "cell_id".to_owned(),
        ..Dpt::new("c1")
    };
    assert_eq!(map.dpt(bad).unwrap_err().code(), "CP-E215");
}

// --- Tsne (issue #43) -------------------------------------------------------------

#[test]
fn tsne_adds_a_float32_cell_embedding() {
    let plan = scan().tsne(Tsne::new("X_pca")).unwrap();
    let embedding = plan.output_schema().embedding("X_tsne").unwrap();
    assert_eq!((embedding.axis, embedding.width), (Axis::Cells, 2));
    assert_eq!(embedding.dtype, FloatDtype::Float32);
    assert_eq!(
        first_line(&plan),
        "TSNE \"X_pca\" -> \"X_tsne\" n_components=2 perplexity=30 metric=Euclidean \
         search=Exact early_exaggeration=12 learning_rate=auto n_epochs=750 init=Pca seed=0"
    );
    assert_eq!(Tsne::new("X_pca").n_neighbors(1000), 91);
    assert_eq!(Tsne::new("X_pca").n_neighbors(50), 49);
}

#[test]
fn tsne_checks_its_arguments() {
    let good = Tsne::new("X_pca");
    let bad = [
        Tsne {
            n_components: 1,
            ..good.clone()
        },
        Tsne {
            n_components: 4,
            ..good.clone()
        },
        Tsne {
            perplexity: 0.5,
            ..good.clone()
        },
        Tsne {
            perplexity: f64::INFINITY,
            ..good.clone()
        },
        Tsne {
            early_exaggeration: f64::NAN,
            ..good.clone()
        },
        Tsne {
            learning_rate: Some(0.0),
            ..good.clone()
        },
        Tsne {
            n_epochs: 249,
            ..good.clone()
        },
        Tsne {
            into: "a b".to_owned(),
            ..good
        },
    ];
    for bad in bad {
        assert_eq!(
            scan().tsne(bad.clone()).unwrap_err().code(),
            "CP-E215",
            "{bad:?}"
        );
    }
    assert_eq!(
        scan().tsne(Tsne::new("none")).unwrap_err().code(),
        "CP-E109"
    );
}

// --- WeightedNeighbors (issue #62) ------------------------------------------------

fn two_embeddings() -> Arc<Plan> {
    scan()
        .tsne(Tsne {
            into: "protein_map".to_owned(),
            ..Tsne::new("X_pca")
        })
        .unwrap()
}

#[test]
fn weighted_neighbors_adds_three_graphs_and_two_columns() {
    let params = WeightedNeighbors::new(("rna", "X_pca"), ("protein", "protein_map"));
    let plan = two_embeddings().weighted_neighbors(params.clone()).unwrap();
    assert_eq!(
        first_line(&plan),
        "WEIGHTED_NEIGHBORS rna=\"X_pca\", protein=\"protein_map\" -> \"distances\", \
         \"connectivities\", \"shared_neighbors\", \"rna_weight\", \"protein_weight\" \
         n_neighbors=20 n_candidates=200"
    );
    assert_eq!(plan.cell_scope(), CellScope::CrossCell);
    assert_eq!(plan.changes_axis(), None);
    let keyed = two_embeddings()
        .weighted_neighbors(WeightedNeighbors {
            key: Some("wnn".to_owned()),
            ..params.clone()
        })
        .unwrap();
    for (plan, prefix) in [(&plan, ""), (&keyed, "wnn_")] {
        for name in ["distances", "connectivities", "shared_neighbors"] {
            let graph = plan
                .output_schema()
                .graph(&format!("{prefix}{name}"))
                .unwrap();
            assert_eq!(
                (graph.axis, graph.dtype),
                (Axis::Cells, FloatDtype::Float32)
            );
        }
        for name in ["rna_weight", "protein_weight"] {
            let name = format!("{prefix}{name}");
            let columns = &plan.output_schema().atlas().cells;
            let column = columns
                .columns
                .iter()
                .find(|column| column.name == name)
                .unwrap();
            assert_eq!(column.dtype, ColumnDtype::Float32);
        }
    }
    assert_eq!(params.shared_bound(1000), 1000 * 999);
    assert_eq!(params.shared_bound(10_000), 1 << 22);
    assert_eq!(params.shared_bound(1_000_000), 1_000_000 * 320);
    assert_eq!(params.shared_bound(0), 0);
}

#[test]
fn weighted_neighbors_checks_its_arguments() {
    let good = WeightedNeighbors::new(("rna", "X_pca"), ("protein", "protein_map"));
    let mut one = good.clone();
    one.modalities.pop();
    let mut three = good.clone();
    three.modalities.push(good.modalities[0].clone());
    let bad = [
        one,
        three,
        WeightedNeighbors::new(("rna", "X_pca"), ("rna", "protein_map")),
        WeightedNeighbors::new(("rna", "X_pca"), ("protein", "X_pca")),
        WeightedNeighbors::new(("", "X_pca"), ("protein", "protein_map")),
        WeightedNeighbors {
            n_neighbors: 1,
            ..good.clone()
        },
        WeightedNeighbors {
            n_candidates: 20,
            ..good.clone()
        },
        WeightedNeighbors {
            key: Some("a/b".to_owned()),
            ..good.clone()
        },
    ];
    for bad in bad {
        let error = two_embeddings()
            .weighted_neighbors(bad.clone())
            .unwrap_err();
        assert_eq!(error.code(), "CP-E215", "{bad:?}");
    }
    let missing = scan().weighted_neighbors(good).unwrap_err();
    assert_eq!(missing.code(), "CP-E109");
}

// --- Umap -----------------------------------------------------------------------

#[test]
fn umap_adds_a_float32_cell_embedding() {
    let plan = scan().umap(Umap::default()).unwrap();
    let embedding = plan.output_schema().embedding("X_umap").unwrap();
    assert_eq!((embedding.axis, embedding.width), (Axis::Cells, 2));
    assert_eq!(embedding.dtype, FloatDtype::Float32);
    assert_eq!(plan.cell_scope(), CellScope::CrossCell);
    assert_eq!(plan.changes_axis(), None);
    assert_eq!(
        first_line(&plan),
        "UMAP \"connectivities\" -> \"X_umap\" n_components=2 min_dist=0.5 spread=1 \
         n_epochs=auto alpha=1 gamma=1 negative_sample_rate=5 init=Spectral seed=0"
    );
    let three = scan()
        .umap(Umap {
            n_components: 3,
            n_epochs: Some(10),
            init: UmapInit::Random,
            into: "X_pca".to_owned(),
            ..Umap::default()
        })
        .unwrap();
    // Replaces the embedding of that name.
    assert_eq!(three.output_schema().embedding("X_pca").unwrap().width, 3);
    assert!(first_line(&three).contains("n_epochs=10"));

    for graph in ["missing", "coexpression"] {
        let error = scan()
            .umap(Umap {
                graph: graph.to_owned(),
                ..Umap::default()
            })
            .unwrap_err();
        assert_eq!(error.code(), "CP-E109", "{graph}");
    }
    for bad in [
        Umap {
            n_components: 0,
            ..Umap::default()
        },
        Umap {
            n_components: 101,
            ..Umap::default()
        },
        Umap {
            n_components: 1 << 40,
            ..Umap::default()
        },
        Umap {
            spread: 0.0,
            ..Umap::default()
        },
        Umap {
            alpha: f64::NAN,
            ..Umap::default()
        },
        Umap {
            min_dist: -0.1,
            ..Umap::default()
        },
        Umap {
            gamma: f64::INFINITY,
            ..Umap::default()
        },
        Umap {
            min_dist: 2.0,
            ..Umap::default()
        },
        Umap {
            into: String::new(),
            ..Umap::default()
        },
        Umap {
            into: "x_PCA".to_owned(),
            ..Umap::default()
        },
    ] {
        assert_eq!(scan().umap(bad).unwrap_err().code(), "CP-E215");
    }
}

// --- Sink -----------------------------------------------------------------------

#[test]
fn sink_keeps_the_schema_and_ends_the_plan() {
    let input = layered().log1p(None, "again").unwrap();
    let plan = input
        .sink(Sink::Zarr {
            path: "out.cpx".to_owned(),
        })
        .unwrap();
    assert_eq!(plan.output_schema(), input.output_schema());
    assert_eq!(plan.cell_scope(), CellScope::PerCell);
    assert_eq!(plan.changes_axis(), None);
    assert_eq!(first_line(&plan), "SINK_ZARR \"out.cpx\"");
    assert_eq!(
        plan.normalize_total(Some(-1.0), Some("counts"), "n")
            .unwrap_err()
            .code(),
        "CP-E216",
        "checked before the arguments"
    );
    let ended = plan.log1p(None, "x").unwrap_err();
    assert_eq!(ended.code(), "CP-E216");
    assert_eq!(
        ended.to_string(),
        "CP-E216: 'log1p' cannot follow 'sink_zarr': a plan ends at its sink"
    );
    assert_eq!(
        plan.sink(Sink::H5ad {
            path: "out.h5ad".to_owned()
        })
        .unwrap_err()
        .code(),
        "CP-E216"
    );
    assert_eq!(
        plan.filter_features(&hvg()).unwrap_err().code(),
        "CP-E216",
        "checked before the predicate is resolved"
    );
    assert_eq!(
        input
            .sink(Sink::H5ad {
                path: String::new()
            })
            .unwrap_err()
            .code(),
        "CP-E215"
    );
}

// --- What the cached state feeds -----------------------------------------------

#[test]
fn a_cell_filter_makes_stored_feature_columns_stale() {
    let filtered = scan()
        .filter_cells(
            &CellExpr::column("batch")
                .null_test(NullTest::IsNull)
                .unwrap(),
        )
        .unwrap();
    let error = filtered
        .resolve(&FeatureExpr::column("n_cells"))
        .unwrap_err();
    assert_eq!(error.code(), "CP-E301");
    assert_eq!(
        error.to_string(),
        "CP-E301: column 'n_cells' was computed before 'filter_cells' changed its inputs"
    );
    assert!(
        filtered
            .resolve(&FeatureExpr::column("n_cells").recompute().unwrap())
            .is_ok()
    );
    // Feature columns without lineage, and cell columns, are read as stored.
    assert!(filtered.resolve(&hvg()).is_ok());
    assert!(filtered.resolve(&CellExpr::column("n_features")).is_ok());
}

#[test]
fn rewriting_a_layer_makes_columns_computed_from_it_stale() {
    let rewritten = scan().log1p(Some("counts"), "counts").unwrap();
    for (error, column) in [
        (
            rewritten
                .resolve(&CellExpr::column("n_features"))
                .unwrap_err(),
            "n_features",
        ),
        (
            rewritten
                .resolve(&FeatureExpr::column("n_cells"))
                .unwrap_err(),
            "n_cells",
        ),
    ] {
        assert_eq!(error.code(), "CP-E301");
        assert_eq!(
            error.to_string(),
            format!("CP-E301: column '{column}' was computed before 'log1p' changed its inputs")
        );
    }
    // `total` comes from log1p, which is not rewritten; a new layer stales nothing.
    assert!(rewritten.resolve(&CellExpr::column("total")).is_ok());
    let new_layer = scan().log1p(Some("counts"), "fresh").unwrap();
    assert!(new_layer.resolve(&CellExpr::column("n_features")).is_ok());
    // Scale rewrites too, and the first rewriter is named.
    let scaled = rewritten.scale(Some("log1p"), "log1p", true, None).unwrap();
    let error = scaled.resolve(&CellExpr::column("total")).unwrap_err();
    assert!(error.to_string().contains("before 'scale'"));
    let error = scaled.resolve(&CellExpr::column("n_features")).unwrap_err();
    assert!(error.to_string().contains("before 'log1p'"));
}

#[test]
fn a_symbol_shared_with_a_removed_feature_names_the_kept_one() {
    let by_symbol = CellExpr::col_by_symbol(Some("counts".to_owned()), "TBCE").unwrap();
    assert_eq!(scan().resolve(&by_symbol).unwrap_err().code(), "CP-E204");
    let kept = scan()
        .select_features(["G2", "G3"].map(str::to_owned))
        .unwrap();
    assert_eq!(
        kept.resolve(&by_symbol).unwrap().to_string(),
        "col('G2', layer='counts')"
    );
    let neither = scan().select_features(["G3".to_owned()]).unwrap();
    let error = neither.resolve(&by_symbol).unwrap_err();
    assert_eq!(error.code(), "CP-E203");
    assert!(
        error
            .to_string()
            .contains("feature 'G1' was removed by 'select_features'")
    );
    // A filter on data removes nothing at build: the symbol stays ambiguous.
    let filtered = scan().filter_features(&hvg()).unwrap();
    assert_eq!(filtered.resolve(&by_symbol).unwrap_err().code(), "CP-E204");
}

#[test]
fn node_ids_count_from_the_scan_and_ignore_what_is_built_on_top() {
    let base = layered().filter_features(&hvg()).unwrap();
    let left = base.log1p(None, "a").unwrap();
    let right = base.pca(None, "X", 1, 0, None).unwrap();
    let ids: Vec<u64> = left.nodes().map(|node| node.id().0).collect();
    assert_eq!(ids, [3, 2, 1, 0]);
    assert_eq!(right.id(), NodeId(3));
    assert_eq!(base.id(), NodeId(2));
}

#[test]
fn every_node_kind_compares_by_its_parameters() {
    let a = layered().pca(None, "X", 2, 0, None).unwrap();
    assert_eq!(*a, *layered().pca(None, "X", 2, 0, None).unwrap());
    assert_ne!(*a, *layered().pca(None, "X", 2, 1, None).unwrap());
    assert_ne!(*a, *layered().scale(None, "X", true, None).unwrap());
    let b = scan().neighbors(neighbors()).unwrap();
    assert_eq!(*b, *scan().neighbors(neighbors()).unwrap());
    assert_ne!(
        *b,
        *scan()
            .neighbors(Neighbors {
                seed: 9,
                ..neighbors()
            })
            .unwrap()
    );
}

#[test]
fn parameters_round_trip_through_serde() {
    let op = CrossCellOp::Pca {
        layer: "log1p".to_owned(),
        into: "X_pca".to_owned(),
        n_components: Some(50),
        seed: 0,
        features: None,
    };
    let json = serde_json::to_string(&op).unwrap();
    assert_eq!(
        json,
        r#"{"op":"pca","layer":"log1p","into":"X_pca","n_components":50,"seed":0}"#
    );
    assert_eq!(serde_json::from_str::<CrossCellOp>(&json).unwrap(), op);
    let masked = CrossCellOp::Pca {
        layer: "log1p".to_owned(),
        into: "X_pca".to_owned(),
        n_components: Some(50),
        seed: 0,
        features: Some(hvg()),
    };
    let json = serde_json::to_string(&masked).unwrap();
    assert!(
        json.ends_with(r#""features":[{"op":"column","name":"highly_variable"}]}"#),
        "{json}"
    );
    assert_eq!(serde_json::from_str::<CrossCellOp>(&json).unwrap(), masked);
    let elementwise = ElementwiseOp::NormalizeTotal {
        target_sum: Some(1e4),
    };
    let json = serde_json::to_string(&elementwise).unwrap();
    assert_eq!(
        serde_json::from_str::<ElementwiseOp>(&json).unwrap(),
        elementwise
    );
    let neighbors = neighbors();
    let json = serde_json::to_string(&neighbors).unwrap();
    assert_eq!(serde_json::from_str::<Neighbors>(&json).unwrap(), neighbors);
    let schema = scan().select_features(["G1".to_owned()]).unwrap();
    let json = serde_json::to_string(schema.output_schema()).unwrap();
    assert_eq!(
        serde_json::from_str::<PlanSchema>(&json).unwrap(),
        *schema.output_schema()
    );
}

#[test]
fn building_a_long_chain_is_linear() {
    // Task 3.8 measured 1.5 s for 3 000 chained feature filters, each walking the chain to
    // resolve its predicate; with the state cached per node, 20 000 take far less.
    let started = Instant::now();
    let mut plan = scan();
    for _ in 0..20_000 {
        plan = plan.filter_features(&hvg()).unwrap();
    }
    assert_eq!(plan.id(), NodeId(20_000));
    assert!(
        started.elapsed().as_secs() < 10,
        "took {:?}",
        started.elapsed()
    );
}
