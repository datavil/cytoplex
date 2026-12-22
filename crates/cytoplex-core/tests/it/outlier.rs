//! Task 6.22: the outlier leaf (`CellExpr::is_outlier`) and the top-n QC metric
//! (`percent_counts_in_top_features`). `Display` writes the Python code, the resolver
//! resolves the judged expression and checks the group column (R6), and the JSON form
//! round-trips through the checked constructors.
#![allow(clippy::unwrap_used)]

use cytoplex_core::{
    AtlasSchema, CellAxis, CellExpr, ExprDtype, ExprJson, FeatureAxis, FeatureIds, OutlierSide,
    QcMetric, Resolver, holds_outlier,
};
use cytoplex_error::CytoplexError;

fn schema() -> AtlasSchema {
    serde_json::from_str(
        r#"{
  "n_cells": 4,
  "n_features": 3,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [
    {"name": "cell_id", "dtype": "String"},
    {"name": "sample", "dtype": "Enum", "n_categories": 2, "ordered": false},
    {"name": "label", "dtype": "String"}
  ]},
  "features": {"columns": [
    {"name": "feature_id", "dtype": "String"},
    {"name": "symbol", "dtype": "String"}
  ]},
  "layers": [{"name": "counts", "dtype": "uint32", "nnz": 6}],
  "embeddings": [],
  "graphs": []
}"#,
    )
    .unwrap()
}

fn resolve(expr: &CellExpr) -> Result<CellExpr, CytoplexError> {
    let schema = schema();
    let features = FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned));
    Resolver::new(&schema, &features, Some("counts"), "pbmc.cpx").resolve(expr)
}

fn top(n: u64) -> CellExpr {
    CellExpr::qc(None, QcMetric::PercentCountsInTopFeatures { n }).unwrap()
}

fn total() -> CellExpr {
    CellExpr::qc(None, QcMetric::TotalCounts).unwrap()
}

fn outlier(input: &CellExpr, by: Option<&str>, side: OutlierSide, constant: f64) -> CellExpr {
    CellExpr::is_outlier(input, 5.0, by.map(str::to_owned), side, constant).unwrap()
}

#[test]
fn leaves_display_as_their_python_constructors() {
    assert_eq!(top(20).to_string(), "percent_counts_in_top_features(20)");
    assert_eq!(
        CellExpr::qc(
            Some("counts".to_owned()),
            QcMetric::PercentCountsInTopFeatures { n: 50 }
        )
        .unwrap()
        .to_string(),
        "percent_counts_in_top_features(50, layer='counts')"
    );
    let flag = outlier(
        &total().log1p().unwrap(),
        Some("sample"),
        OutlierSide::Both,
        1.0,
    );
    assert_eq!(
        flag.to_string(),
        "is_outlier(total_counts().log1p(), 5.0, by='sample')"
    );
    assert_eq!(flag.dtype(), ExprDtype::Boolean);
    assert!(holds_outlier(flag.node()));
    assert!(!flag.is_metadata_only());
    assert_eq!(
        outlier(&top(20), None, OutlierSide::Higher, 1.4826).to_string(),
        "is_outlier(percent_counts_in_top_features(20), 5.0, side='higher', constant=1.4826)"
    );
}

#[test]
fn the_resolver_resolves_the_input_and_checks_the_group_column() {
    let resolved = resolve(&outlier(&total(), Some("sample"), OutlierSide::Both, 1.0)).unwrap();
    assert_eq!(
        resolved.to_string(),
        "is_outlier(total_counts(layer='counts'), 5.0, by='sample')"
    );
    assert_eq!(resolved.dtype(), ExprDtype::Boolean);
    // A misspelled group column: CP-E210 with the close match.
    let error = resolve(&outlier(&total(), Some("samples"), OutlierSide::Both, 1.0)).unwrap_err();
    assert_eq!(error.code(), "CP-E210");
    assert!(error.to_string().contains("'sample'"), "{error}");
    // A string column is not numeric once resolved.
    let label = CellExpr::column("label");
    let error = resolve(&outlier(&label, None, OutlierSide::Both, 1.0)).unwrap_err();
    assert_eq!(error.code(), "CP-E205");
    assert!(error.to_string().contains("is_outlier"), "{error}");
    // n = 0 is refused when the leaf is built.
    let error = CellExpr::qc(None, QcMetric::PercentCountsInTopFeatures { n: 0 }).unwrap_err();
    assert_eq!(error.code(), "CP-E215");
}

#[test]
fn leaves_round_trip_through_json() {
    for expr in [
        top(1),
        CellExpr::qc(
            Some("counts".to_owned()),
            QcMetric::PercentCountsInTopFeatures { n: 500 },
        )
        .unwrap(),
        outlier(
            &total().log1p().unwrap(),
            Some("sample"),
            OutlierSide::Both,
            1.0,
        ),
        outlier(&top(20), None, OutlierSide::Lower, 1.4826),
    ] {
        let json = ExprJson::from_expr(&expr);
        let text = serde_json::to_string(&json).unwrap();
        let back: ExprJson = serde_json::from_str(&text).unwrap();
        let rebuilt: CellExpr = back.to_expr("test").unwrap();
        assert_eq!(rebuilt, expr, "{text}");
        assert_eq!(rebuilt.depth(), expr.depth());
    }
    // Metrics without `n` write none, as before.
    let text = serde_json::to_string(&ExprJson::from_expr(&total())).unwrap();
    assert!(!text.contains("\"n\""), "{text}");
    let refused = |text: &str, axis_features: bool| {
        let json: ExprJson = serde_json::from_str(text).unwrap();
        let error = if axis_features {
            json.to_expr::<FeatureAxis>("test").map(|_| ()).unwrap_err()
        } else {
            json.to_expr::<CellAxis>("test").map(|_| ()).unwrap_err()
        };
        error.code()
    };
    // `n` must come with percent_counts_in_top_features, and only with it.
    assert_eq!(
        refused(
            r#"[{"op": "qc", "metric": "percent_counts_in_top_features", "layer": null, "features": null}]"#,
            false
        ),
        "CP-E217"
    );
    assert_eq!(
        refused(
            r#"[{"op": "qc", "metric": "total_counts", "layer": null, "features": null, "n": 3}]"#,
            false
        ),
        "CP-E217"
    );
    let flag = r#"[{"op": "is_outlier", "input": [{"op": "column", "name": "x"}], "n_mads": 3.0, "by": null, "side": "both", "constant": 1.0}]"#;
    // A cell expression only; the constructor's checks apply.
    assert_eq!(refused(flag, true), "CP-E217");
    assert_eq!(refused(&flag.replace("3.0", "-1.0"), false), "CP-E215");
    assert_eq!(refused(&flag.replace("1.0}", "0.0}"), false), "CP-E215");
    // An outlier flag does not judge another one.
    let json: ExprJson = serde_json::from_str(flag).unwrap();
    let inner: CellExpr = json.to_expr("test").unwrap();
    assert_eq!(
        CellExpr::is_outlier(&inner, 1.0, None, OutlierSide::Both, 1.0)
            .unwrap_err()
            .code(),
        "CP-E205"
    );
}
