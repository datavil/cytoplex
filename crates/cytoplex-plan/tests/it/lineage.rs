//! Task 3.8 Done when: `n_features` read after `filter_features` raises `CP-E301`.
//!
//! A stored derived cell column (its `schema.json` entry records `lineage`) was computed
//! over every feature; after a node that changes the feature axis it is stale. The check
//! runs when the plan is built (R6), whichever features the filter keeps; `.recompute()`
//! lets the read through, and needs the lineage (`CP-E302`).
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use cytoplex_core::{BinaryOp, CellExpr, ExprDtype, FeatureExpr, FeatureIds, Literal, Source};
use cytoplex_plan::Plan;

fn plan() -> Arc<Plan> {
    let schema = serde_json::from_str(
        r#"{
  "n_cells": 2,
  "n_features": 3,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [
    {"name": "cell_id", "dtype": "String"},
    {"name": "n_features", "dtype": "UInt32", "lineage": {"layer": "counts", "node": "n3"}},
    {"name": "louvain", "dtype": "Enum", "n_categories": 2, "ordered": false, "lineage": {"layer": "log1p", "node": "n9"}},
    {"name": "batch", "dtype": "String"}
  ]},
  "features": {"columns": [
    {"name": "feature_id", "dtype": "String"},
    {"name": "highly_variable", "dtype": "Boolean"},
    {"name": "n_cells", "dtype": "UInt32", "lineage": {"layer": "counts", "node": "n4"}}
  ]},
  "layers": [
    {"name": "counts", "dtype": "uint32", "nnz": 3},
    {"name": "log1p", "dtype": "float32", "nnz": 3}
  ],
  "embeddings": [],
  "graphs": []
}"#,
    )
    .unwrap();
    Plan::scan(
        "pbmc.cpx",
        schema,
        FeatureIds::new(["CD3E", "CD4", "MS4A1"].map(str::to_owned)),
    )
}

fn highly_variable() -> FeatureExpr {
    FeatureExpr::column("highly_variable")
}

fn n_features() -> CellExpr {
    CellExpr::column("n_features")
}

#[test]
fn n_features_read_after_filter_features_is_ky_e301() {
    let scan = plan();
    // Before the filter the stored column is current.
    assert_eq!(
        scan.resolve(&n_features()).unwrap().dtype(),
        ExprDtype::Numeric
    );

    let filtered = scan.filter_features(&highly_variable()).unwrap();
    let error = filtered.resolve(&n_features()).unwrap_err();
    assert_eq!(error.code(), "CP-E301");
    assert_eq!(
        error.to_string(),
        "CP-E301: column 'n_features' was computed before 'filter_features' changed its inputs"
    );
    // Inside a larger expression, and through `feature(...)`, too.
    let larger = CellExpr::binary(n_features(), BinaryOp::Gt, Literal::Int(200)).unwrap();
    assert_eq!(filtered.resolve(&larger).unwrap_err().code(), "CP-E301");
    for name in ["n_features", "meta:n_features"] {
        let feature = CellExpr::feature(name).unwrap();
        assert_eq!(filtered.resolve(&feature).unwrap_err().code(), "CP-E301");
    }
    // Also further downstream, past other nodes.
    let downstream = filtered.with_default_layer("counts").unwrap();
    assert_eq!(
        downstream.resolve(&n_features()).unwrap_err().code(),
        "CP-E301"
    );
    // The plan below the filter is unchanged (R2).
    assert!(scan.resolve(&n_features()).is_ok());
}

#[test]
fn recompute_lets_the_read_through() {
    let filtered = plan().filter_features(&highly_variable()).unwrap();
    let recomputed = n_features().recompute().unwrap();
    assert_eq!(
        recomputed.to_string(),
        "cell_column('n_features').recompute()"
    );
    let resolved = filtered.resolve(&recomputed).unwrap();
    assert_eq!(
        resolved.to_string(),
        "cell_column('n_features').recompute()"
    );
    assert_eq!(resolved.dtype(), ExprDtype::Numeric);
    assert!(matches!(
        resolved.node().as_ref(),
        cytoplex_core::ExprNode::Source(Source::Recompute { name }) if name == "n_features"
    ));
    // It reads the matrix, so it never lowers to a Polars column read of the stale value.
    assert!(!resolved.is_metadata_only());
    assert!(resolved.to_polars().is_none());
    // Resolving it again gives it back; recompute is idempotent.
    assert_eq!(filtered.resolve(&resolved).unwrap(), resolved);
    assert_eq!(recomputed.recompute().unwrap(), recomputed);
    // The stored categorical keeps its rules: an unordered Enum cannot be ordered.
    let louvain = CellExpr::column("louvain").recompute().unwrap();
    let ordered = CellExpr::binary(louvain, BinaryOp::Lt, Literal::String("a".into())).unwrap();
    assert_eq!(filtered.resolve(&ordered).unwrap_err().code(), "CP-E205");
}

#[test]
fn columns_without_lineage_are_not_stale() {
    let filtered = plan().filter_features(&highly_variable()).unwrap();
    assert!(filtered.resolve(&CellExpr::column("batch")).is_ok());
    assert!(filtered.resolve(&CellExpr::column("cell_id")).is_ok());
    // Feature table columns are per feature: a feature filter does not change a kept
    // feature's value.
    assert!(filtered.resolve(&FeatureExpr::column("n_cells")).is_ok());
    // A second feature filter on the first one resolves its predicate normally.
    let twice = filtered.filter_features(&highly_variable()).unwrap();
    // The first feature filter is the one named.
    assert_eq!(twice.feature_axis_changed_by(), Some("filter_features"));
    assert_eq!(plan().feature_axis_changed_by(), None);
}

#[test]
fn recompute_needs_lineage_and_a_plain_column() {
    let scan = plan();
    let error = scan
        .resolve(&CellExpr::column("batch").recompute().unwrap())
        .unwrap_err();
    assert_eq!(error.code(), "CP-E302");
    assert_eq!(
        error.to_string(),
        "CP-E302: cell_column('batch').recompute() asks to recompute cell column 'batch', \
         but the store records no lineage for it"
    );
    let missing = scan
        .resolve(&CellExpr::column("n_feature").recompute().unwrap())
        .unwrap_err();
    assert_eq!(missing.code(), "CP-E210");

    let sum = CellExpr::binary(n_features(), BinaryOp::Add, Literal::Int(1)).unwrap();
    let error = sum.recompute().unwrap_err();
    assert_eq!(error.code(), "CP-E213");
    assert_eq!(
        error.to_string(),
        "CP-E213: '.recompute()' needs a plain column read such as \
         cell_column('n_features').recompute(), got cell_column('n_features') + 1"
    );
    let profile = FeatureExpr::profile(None, "AAAC-1")
        .recompute()
        .unwrap_err();
    assert_eq!(profile.code(), "CP-E213");
    assert!(
        profile
            .to_string()
            .contains("feature_column('n_cells').recompute()")
    );
    // A feature column with lineage can be recomputed too.
    let n_cells = FeatureExpr::column("n_cells").recompute().unwrap();
    assert_eq!(
        scan.resolve(&n_cells).unwrap().to_string(),
        n_cells.to_string()
    );
}

#[test]
fn filter_features_resolves_its_predicate_and_needs_a_boolean() {
    let scan = plan();
    let filtered = scan.filter_features(&highly_variable()).unwrap();
    assert_eq!(
        filtered.to_string(),
        "FILTER_FEATURES feature_column('highly_variable')\nSCAN \"pbmc.cpx\" (2 cells x 3 features)"
    );
    // Same predicate, same plan; another predicate, another plan.
    assert_eq!(
        *filtered,
        *scan.filter_features(&highly_variable()).unwrap()
    );
    let other = scan
        .filter_features(
            &FeatureExpr::binary(
                FeatureExpr::column("n_cells"),
                BinaryOp::Gt,
                Literal::Int(0),
            )
            .unwrap(),
        )
        .unwrap();
    assert_ne!(*filtered, *other);
    // Members and columns are kept, the feature count becomes a bound (task 4.1); no
    // feature is known to be removed.
    assert_eq!(filtered.schema().features, scan.schema().features);
    assert_eq!(filtered.schema().n_features, scan.schema().n_features);
    assert_eq!(filtered.output_schema().n_features(), None);
    assert!(filtered.removed_features().is_empty());
    assert_eq!(filtered.root().source(), "pbmc.cpx");

    let error = scan
        .filter_features(&FeatureExpr::column("n_cells"))
        .unwrap_err();
    assert_eq!(error.code(), "CP-E205");
    assert_eq!(
        error.to_string(),
        "CP-E205: 'filter_features' needs a boolean feature expression, got a numeric expression: \
         feature_column('n_cells')"
    );
    let unknown = scan
        .filter_features(&FeatureExpr::column("hvg"))
        .unwrap_err();
    assert_eq!(unknown.code(), "CP-E210");
}
