//! `col(...)` on either axis (issue 74): what a name means on the cells and on the
//! features, the axis an expression of names runs over (`Resolver::infer_axis`), and each
//! rejection. The grammar is docs/col_names.md.
#![allow(clippy::unwrap_used)]

use cytoplex_core::{
    AtlasSchema, Axis, BinaryOp, CellExpr, ColExpr, ExprJson, FeatureExpr, FeatureIds, Literal,
    Resolver,
};
use cytoplex_error::CytoplexError;

/// A column `label` on both tables, a feature column named like the feature ID `G2`, a
/// layer and a feature embedding both named `pca`.
const SCHEMA: &str = r#"{
  "n_cells": 4,
  "n_features": 4,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [
    {"name": "cell_id", "dtype": "String"},
    {"name": "n_counts", "dtype": "Float64"},
    {"name": "label", "dtype": "Enum", "n_categories": 3, "ordered": false}
  ]},
  "features": {"columns": [
    {"name": "feature_id", "dtype": "String"},
    {"name": "symbol", "dtype": "Enum", "n_categories": 4, "ordered": false},
    {"name": "label", "dtype": "Enum", "n_categories": 3, "ordered": false},
    {"name": "highly_variable", "dtype": "Boolean"},
    {"name": "G2", "dtype": "Float32"}
  ]},
  "layers": [
    {"name": "counts", "dtype": "uint32", "nnz": 10},
    {"name": "pca", "dtype": "float32", "nnz": 10}
  ],
  "embeddings": [
    {"name": "X_pca", "axis": "cells", "width": 3, "dtype": "float32"},
    {"name": "loadings", "axis": "features", "width": 3, "dtype": "float32"},
    {"name": "pca", "axis": "features", "width": 2, "dtype": "float32"}
  ],
  "graphs": []
}"#;

fn schema() -> AtlasSchema {
    serde_json::from_str(SCHEMA).unwrap()
}

/// `G1` to `G4`; the symbol `S2` is shared, `G4` is the symbol of `G3`.
fn features() -> FeatureIds {
    FeatureIds::new(["G1", "G2", "G3", "G4", "G5"].map(str::to_owned)).with_symbols(
        [Some("S1"), Some("S2"), Some("G4"), Some("S2"), None]
            .map(|symbol| symbol.map(str::to_owned)),
    )
}

fn with_resolver<T>(run: impl FnOnce(&Resolver<'_>) -> T) -> T {
    let schema = schema();
    let features = features();
    run(&Resolver::new(
        &schema,
        &features,
        Some("counts"),
        "pbmc.cpx",
    ))
}

fn on_cells(expr: &ColExpr) -> Result<String, CytoplexError> {
    let expr: CellExpr = expr.on_axis();
    with_resolver(|resolver| resolver.resolve(&expr).map(|resolved| resolved.to_string()))
}

fn on_features(expr: &ColExpr) -> Result<String, CytoplexError> {
    let expr: FeatureExpr = expr.on_axis();
    with_resolver(|resolver| resolver.resolve(&expr).map(|resolved| resolved.to_string()))
}

fn axis_of(expr: &ColExpr) -> Result<Axis, CytoplexError> {
    with_resolver(|resolver| resolver.infer_axis("filter", expr))
}

fn col(name: &str) -> ColExpr {
    ColExpr::col(name).unwrap()
}

fn in_layer(layer: &str, name: &str) -> ColExpr {
    ColExpr::col_in_layer(layer, name).unwrap()
}

fn by_symbol(symbol: &str) -> ColExpr {
    ColExpr::col_by_symbol(None, symbol).unwrap()
}

#[test]
fn a_name_is_read_on_the_axis_it_is_used_on() {
    let label = col("label");
    assert_eq!(on_cells(&label).unwrap(), "cell_column('label')");
    assert_eq!(on_features(&label).unwrap(), "feature_column('label')");
    assert_eq!(on_cells(&col("G1")).unwrap(), "col('G1', layer='counts')");
    assert_eq!(on_cells(&col("S1")).unwrap(), "col('G1', layer='counts')");
    assert_eq!(on_features(&col("G2")).unwrap(), "feature_column('G2')");
    assert_eq!(
        on_features(&col("meta:symbol")).unwrap(),
        "feature_column('symbol')"
    );
    assert_eq!(
        on_features(&col("counts:AAAC-1")).unwrap(),
        "col('AAAC-1', layer='counts')"
    );
    assert_eq!(
        on_cells(&col("X_pca:2")).unwrap(),
        "cell_embedding('X_pca', 2)"
    );
    assert_eq!(
        on_features(&col("loadings:2")).unwrap(),
        "feature_embedding('loadings', 2)"
    );
    for (result, name) in [
        (on_cells(&col("loadings:0")), "loadings:0"),
        (on_cells(&col("highly_variable")), "highly_variable"),
        (on_features(&col("X_pca:0")), "X_pca:0"),
    ] {
        let error = result.unwrap_err();
        assert_eq!(error.code(), "CP-E210");
        assert!(
            error
                .to_string()
                .contains(&format!("unknown name '{name}'"))
        );
    }
    // A layer and an embedding of one name: no priority.
    let error = on_features(&col("pca:1")).unwrap_err();
    assert_eq!(error.code(), "CP-E201");
    assert!(
        error
            .to_string()
            .contains("'pca:1 (cell)', 'pca:1 (embedding component)'")
    );
}

#[test]
fn with_a_layer_a_name_is_always_matrix_values() {
    // `label` is a column of both tables, but no feature.
    let error = on_cells(&in_layer("counts", "label")).unwrap_err();
    assert_eq!(error.code(), "CP-E210");
    assert!(error.to_string().contains("feature_id or symbol"));
    assert_eq!(
        on_features(&in_layer("pca", "label")).unwrap(),
        "col('label', layer='pca')"
    );
    // The ID first, then the symbol; the text is taken as written.
    assert_eq!(
        on_cells(&in_layer("pca", "G4")).unwrap(),
        "col('G4', layer='pca')"
    );
    assert_eq!(
        on_cells(&in_layer("pca", "S1")).unwrap(),
        "col('G1', layer='pca')"
    );
    assert_eq!(
        on_cells(&in_layer("pca", "S2")).unwrap_err().code(),
        "CP-E204"
    );
    assert_eq!(
        on_features(&in_layer("pca", "run:AAAC-1")).unwrap(),
        "col('run:AAAC-1', layer='pca')"
    );
    for axis in [on_cells, on_features] {
        assert_eq!(
            axis(&in_layer("lognorm", "G1")).unwrap_err().code(),
            "CP-E109"
        );
    }
    assert_eq!(
        ColExpr::col_in_layer("pca", "").unwrap_err().code(),
        "CP-E208"
    );
}

#[test]
fn by_symbol_names_the_symbol_whatever_else_has_the_name() {
    // `G4` is a feature ID and the symbol of `G3`.
    assert_eq!(on_cells(&col("G4")).unwrap(), "col('G4', layer='counts')");
    assert_eq!(
        on_cells(&by_symbol("G4")).unwrap(),
        "col('G3', layer='counts')"
    );
    assert_eq!(by_symbol("G4").to_string(), "col('G4', by='symbol')");
    let error = on_features(&by_symbol("G4")).unwrap_err();
    assert_eq!(error.code(), "CP-E210");
    assert!(error.to_string().contains("by='symbol' names a feature"));
    assert_eq!(axis_of(&by_symbol("G4")).unwrap(), Axis::Cells);
}

#[test]
fn the_axis_is_the_one_the_names_are_found_on() {
    for (expr, axis) in [
        (col("n_counts"), Axis::Cells),
        (col("G1"), Axis::Cells),
        (col("S1"), Axis::Cells),
        (col("X_pca:0"), Axis::Cells),
        (in_layer("counts", "S1"), Axis::Cells),
        (col("highly_variable"), Axis::Features),
        (col("symbol"), Axis::Features),
        (col("loadings:0"), Axis::Features),
        // An ambiguous symbol is a name of the cells too: resolving it says which.
        (col("S2"), Axis::Cells),
    ] {
        assert_eq!(axis_of(&expr).unwrap(), axis, "{expr}");
    }
    let both = ColExpr::binary(
        col("symbol")
            .null_test(cytoplex_core::NullTest::IsNull)
            .unwrap(),
        BinaryOp::Or,
        col("highly_variable").not().unwrap(),
    )
    .unwrap();
    assert_eq!(axis_of(&both).unwrap(), Axis::Features);
}

#[test]
fn a_name_on_both_axes_is_refused_naming_both_matches() {
    let error = axis_of(&col("label")).unwrap_err();
    assert_eq!(error.code(), "CP-E222");
    assert_eq!(
        error.to_string(),
        "CP-E222: 'label' in filter() names something on both axes: \
         cell_column('label') and feature_column('label')"
    );
    assert!(error.hint().contains("axis='cells' or axis='features'"));
    let error = axis_of(&col("G2")).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("col('G2', layer='counts') and feature_column('G2')")
    );
    // Another name of one axis does not settle it.
    let mixed = ColExpr::binary(col("n_counts"), BinaryOp::Eq, col("label")).unwrap();
    assert_eq!(axis_of(&mixed).unwrap_err().code(), "CP-E222");
}

#[test]
fn names_of_two_axes_and_names_of_none_are_refused() {
    let mixed = ColExpr::binary(col("n_counts"), BinaryOp::Gt, col("highly_variable")).unwrap();
    let error = axis_of(&mixed).unwrap_err();
    assert_eq!(error.code(), "CP-E202");
    assert!(error.to_string().contains("cell_column('n_counts')"));
    assert!(
        error
            .to_string()
            .contains("feature_column('highly_variable')")
    );

    let error = axis_of(&col("highly_variabel")).unwrap_err();
    assert_eq!(error.code(), "CP-E210");
    let text = error.to_string();
    assert!(text.contains("the cell table"), "{text}");
    assert!(text.contains("the feature table"), "{text}");
    assert!(text.contains("did you mean 'highly_variable'"), "{text}");
}

#[test]
fn a_short_name_that_is_no_feature_column_is_a_cell_id() {
    // Looked up when the plan runs: the plan holds no cell IDs.
    assert_eq!(
        on_features(&col("AAAC-1")).unwrap(),
        "col('AAAC-1', layer='counts')"
    );
    // A feature column goes first; `layer=` reads the cell of that name.
    assert_eq!(on_features(&col("G2")).unwrap(), "feature_column('G2')");
    assert_eq!(
        on_features(&in_layer("counts", "G2")).unwrap(),
        "col('G2', layer='counts')"
    );
    // Without a layer to read it can only be a column.
    let expr: FeatureExpr = col("highly_variabel").on_axis();
    let error = Resolver::new(&schema(), &features(), None, "pbmc.cpx")
        .resolve(&expr)
        .unwrap_err();
    assert_eq!(error.code(), "CP-E210");
    let text = error.to_string();
    assert!(text.contains("for a cell ID, pass layer="), "{text}");
    assert!(text.contains("did you mean 'highly_variable'"), "{text}");
}

#[test]
fn a_cell_id_is_never_guessed_without_the_axis() {
    // The plan holds no cell IDs: with a layer it could be one, so the error asks.
    for expr in [
        in_layer("counts", "AAAC-1"),
        col("counts:AAAC-1"),
        col("AAAC-1"),
    ] {
        let error = axis_of(&expr).unwrap_err();
        assert_eq!(error.code(), "CP-E210");
        assert!(
            error.to_string().contains("pass axis='features'"),
            "{error}"
        );
        assert_eq!(on_features(&expr).unwrap(), "col('AAAC-1', layer='counts')");
    }
}

#[test]
fn unresolved_names_come_back_from_json() {
    for expr in [col("counts:G1"), in_layer("counts", "a:b"), by_symbol("S1")] {
        let expr = CellExpr::binary(
            expr.on_axis::<cytoplex_core::CellAxis>(),
            BinaryOp::Gt,
            Literal::Int(1),
        )
        .unwrap();
        let text = serde_json::to_string(&ExprJson::from_expr(&expr)).unwrap();
        let json: ExprJson = serde_json::from_str(&text).unwrap();
        assert_eq!(
            json.to_expr::<cytoplex_core::CellAxis>("test").unwrap(),
            expr
        );
    }
}
