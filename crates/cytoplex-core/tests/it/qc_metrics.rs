//! Task 6.1: QC metrics as expression leaves. `CellExpr::qc` builds them, `Display`
//! writes the Python code, the resolver names the layer and checks the feature set (a
//! boolean predicate on feature-table columns, R6), and the JSON form round-trips.
#![allow(clippy::unwrap_used)]

use cytoplex_core::{
    AtlasSchema, BinaryOp, CellExpr, ExprJson, FeatureExpr, FeatureIds, Literal, Operand, QcMetric,
    Resolver, StrFunction,
};
use cytoplex_error::CytoplexError;

fn schema() -> AtlasSchema {
    serde_json::from_str(
        r#"{
  "n_cells": 4,
  "n_features": 3,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [{"name": "cell_id", "dtype": "String"}]},
  "features": {"columns": [
    {"name": "feature_id", "dtype": "String"},
    {"name": "symbol", "dtype": "Enum", "n_categories": 3, "ordered": false},
    {"name": "n_cells", "dtype": "Int64"}
  ]},
  "layers": [
    {"name": "counts", "dtype": "uint32", "nnz": 6},
    {"name": "log1p", "dtype": "float32", "nnz": 6}
  ],
  "embeddings": [],
  "graphs": []
}"#,
    )
    .unwrap()
}

fn mitochondrial() -> FeatureExpr {
    FeatureExpr::column("symbol")
        .str(StrFunction::StartsWith("MT-".to_owned()))
        .unwrap()
}

fn resolve(expr: &CellExpr, default_layer: Option<&str>) -> Result<CellExpr, CytoplexError> {
    let schema = schema();
    let features = FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned));
    Resolver::new(&schema, &features, default_layer, "pbmc.cpx").resolve(expr)
}

fn qc(layer: Option<&str>, metric: QcMetric) -> CellExpr {
    CellExpr::qc(layer.map(str::to_owned), metric).unwrap()
}

#[test]
fn qc_leaves_display_as_their_python_constructors() {
    assert_eq!(
        qc(None, QcMetric::TotalCounts).to_string(),
        "total_counts()"
    );
    assert_eq!(
        qc(Some("counts"), QcMetric::FeaturesDetected).to_string(),
        "features_detected(layer='counts')"
    );
    let percent = qc(
        Some("counts"),
        QcMetric::PercentCountsIn {
            features: mitochondrial(),
        },
    );
    assert_eq!(
        percent.to_string(),
        "percent_counts_in(feature_column('symbol').str.starts_with('MT-'), layer='counts')"
    );
    let total_in = qc(
        None,
        QcMetric::TotalCountsIn {
            features: mitochondrial(),
        },
    );
    assert_eq!(
        total_in.to_string(),
        "total_counts_in(feature_column('symbol').str.starts_with('MT-'))"
    );
    assert!(!percent.is_metadata_only());
    // A QC leaf is numeric: arithmetic and comparisons build on it.
    let filter = CellExpr::binary(
        Operand::Expr(percent.clone()),
        BinaryOp::Lt,
        Operand::Literal(Literal::Float(5.0)),
    )
    .unwrap();
    assert_eq!(
        filter.to_string(),
        "percent_counts_in(feature_column('symbol').str.starts_with('MT-'), layer='counts') < 5.0"
    );
}

#[test]
fn resolving_names_the_layer_and_resolves_the_feature_set() {
    let resolved = resolve(&qc(None, QcMetric::TotalCounts), Some("counts")).unwrap();
    assert_eq!(resolved.to_string(), "total_counts(layer='counts')");
    let missing = resolve(&qc(None, QcMetric::FeaturesDetected), None).unwrap_err();
    assert_eq!(missing.code(), "CP-E211");
    let unknown_layer = resolve(&qc(Some("raw"), QcMetric::TotalCounts), None).unwrap_err();
    assert_eq!(unknown_layer.code(), "CP-E109");
    let percent = qc(
        Some("log1p"),
        QcMetric::PercentCountsIn {
            features: mitochondrial(),
        },
    );
    assert_eq!(
        resolve(&percent, None).unwrap().to_string(),
        "percent_counts_in(feature_column('symbol').str.starts_with('MT-'), layer='log1p')"
    );
}

#[test]
fn a_feature_set_must_be_a_boolean_predicate_on_feature_columns() {
    // Numeric at construction: refused at once.
    let numeric = FeatureExpr::cell_values(None, "AAAC-1");
    let error = CellExpr::qc(None, QcMetric::TotalCountsIn { features: numeric }).unwrap_err();
    assert_eq!(error.code(), "CP-E205");
    assert!(error.to_string().contains("total_counts_in"), "{error}");
    // A column of unknown dtype is accepted, then refused when it resolves to an integer.
    let integer = qc(
        Some("counts"),
        QcMetric::TotalCountsIn {
            features: FeatureExpr::column("n_cells"),
        },
    );
    let error = resolve(&integer, None).unwrap_err();
    assert_eq!(error.code(), "CP-E205");
    assert!(
        error.to_string().contains("feature_column('n_cells')"),
        "{error}"
    );
    // A boolean predicate reading matrix values is not a feature set.
    let profile = FeatureExpr::cell_values(Some("counts".to_owned()), "AAAC-1");
    let reads_matrix = FeatureExpr::binary(
        Operand::Expr(profile),
        BinaryOp::Gt,
        Operand::Literal(Literal::Int(0)),
    )
    .unwrap();
    let error = resolve(
        &qc(
            Some("counts"),
            QcMetric::PercentCountsIn {
                features: reads_matrix,
            },
        ),
        None,
    )
    .unwrap_err();
    assert_eq!(error.code(), "CP-E205");
    assert!(error.to_string().contains("matrix"), "{error}");
    // An unknown feature column is the usual CP-E210.
    let unknown = qc(
        Some("counts"),
        QcMetric::TotalCountsIn {
            features: FeatureExpr::column("mito"),
        },
    );
    assert_eq!(resolve(&unknown, None).unwrap_err().code(), "CP-E210");
}

#[test]
fn qc_leaves_round_trip_through_json() {
    for expr in [
        qc(None, QcMetric::TotalCounts),
        qc(Some("counts"), QcMetric::FeaturesDetected),
        qc(
            Some("counts"),
            QcMetric::TotalCountsIn {
                features: mitochondrial(),
            },
        ),
        qc(
            None,
            QcMetric::PercentCountsIn {
                features: mitochondrial(),
            },
        ),
    ] {
        let json = ExprJson::from_expr(&expr);
        let text = serde_json::to_string(&json).unwrap();
        let back: ExprJson = serde_json::from_str(&text).unwrap();
        let rebuilt: CellExpr = back.to_expr("test").unwrap();
        assert_eq!(rebuilt, expr, "{text}");
        assert_eq!(rebuilt.depth(), expr.depth());
    }
    let text = r#"[{"op": "qc", "metric": "total_counts", "layer": null, "features": null}]"#;
    let json: ExprJson = serde_json::from_str(text).unwrap();
    assert_eq!(
        json.to_expr::<cytoplex_core::CellAxis>("test")
            .unwrap()
            .to_string(),
        "total_counts()"
    );
    // A metric and its feature set must agree; QC is cell-axis only.
    let without_features =
        r#"[{"op": "qc", "metric": "percent_counts_in", "layer": null, "features": null}]"#;
    let json: ExprJson = serde_json::from_str(without_features).unwrap();
    assert_eq!(
        json.to_expr::<cytoplex_core::CellAxis>("test")
            .unwrap_err()
            .code(),
        "CP-E217"
    );
    let json: ExprJson = serde_json::from_str(text).unwrap();
    assert_eq!(
        json.to_expr::<cytoplex_core::FeatureAxis>("test")
            .unwrap_err()
            .code(),
        "CP-E217"
    );
}

#[test]
fn a_nested_feature_set_counts_against_the_expansion_budget() {
    // A feature set of 2^19 nodes once expanded (each `&` uses the entry before twice),
    // under a cell expression that uses the QC leaf 2^19 times: refused.
    let mut features = vec![r#"{"op": "column", "name": "flag"}"#.to_owned()];
    for level in 0..18 {
        features.push(format!(
            r#"{{"op": "binary", "operator": "&", "left": {level}, "right": {level}}}"#
        ));
    }
    let mut entries = vec![format!(
        r#"{{"op": "qc", "metric": "total_counts_in", "layer": null, "features": [{}]}}"#,
        features.join(", ")
    )];
    for level in 0..18 {
        entries.push(format!(
            r#"{{"op": "binary", "operator": "+", "left": {level}, "right": {level}}}"#
        ));
    }
    let json: ExprJson = serde_json::from_str(&format!("[{}]", entries.join(", "))).unwrap();
    let error = json.to_expr::<cytoplex_core::CellAxis>("test").unwrap_err();
    assert_eq!(error.code(), "CP-E217");
    assert!(error.to_string().contains("expands"), "{error}");
}
