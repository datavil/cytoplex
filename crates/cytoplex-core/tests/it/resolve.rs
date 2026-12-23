//! Task 3.5: the feature resolver. Short and full names resolve by kind against the
//! schema with no priority order (`CP-E201`), every constructor's names are checked
//! (`CP-E210`, `CP-E211`, `CP-E109`), column kinds come from the schema and operations
//! are checked again (`CP-E205`). The grammar is docs/col_names.md.
#![allow(clippy::unwrap_used)]

use cytoplex_core::{
    AtlasSchema, BinaryOp, CellExpr, ColumnDtype, ColumnSchema, ExprDtype, ExprNode, FeatureExpr,
    FeatureIds, Literal, Resolver, Source, StrFunction,
};
use cytoplex_error::CytoplexError;

/// A store with a layer named `meta`, a layer and an embedding both named `log1p`, a
/// cell column `CD4` that is also a feature ID, and a feature `cluster` that is also a
/// column.
const SCHEMA: &str = r#"{
  "n_cells": 4,
  "n_features": 6,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [
    {"name": "cell_id", "dtype": "String"},
    {"name": "n_features", "dtype": "Int32"},
    {"name": "cluster", "dtype": "Enum", "n_categories": 3, "ordered": false},
    {"name": "stage", "dtype": "Enum", "n_categories": 3, "ordered": true},
    {"name": "is_doublet", "dtype": "Boolean"},
    {"name": "CD4", "dtype": "Float32"}
  ]},
  "features": {"columns": [
    {"name": "feature_id", "dtype": "String"},
    {"name": "highly_variable", "dtype": "Boolean"}
  ]},
  "layers": [
    {"name": "counts", "dtype": "uint32", "nnz": 10},
    {"name": "log1p", "dtype": "float32", "nnz": 10},
    {"name": "meta", "dtype": "float32", "nnz": 10}
  ],
  "embeddings": [
    {"name": "loadings", "axis": "features", "width": 3, "dtype": "float32"},
    {"name": "log1p", "axis": "cells", "width": 2, "dtype": "float32"},
    {"name": "pca", "axis": "cells", "width": 3, "dtype": "float32"}
  ],
  "graphs": []
}"#;

fn schema() -> AtlasSchema {
    serde_json::from_str(SCHEMA).unwrap()
}

fn features() -> FeatureIds {
    FeatureIds::new(
        ["CD3E", "CD4", "MS4A1", "cluster", "0", "a:b"]
            .into_iter()
            .map(str::to_owned),
    )
}

/// Resolve `expr` with default layer `layer`.
fn resolve_cell(expr: &CellExpr, layer: Option<&str>) -> Result<CellExpr, CytoplexError> {
    let (schema, features) = (schema(), features());
    Resolver::new(&schema, &features, layer, "pbmc.cpx").resolve(expr)
}

fn resolve_feature(expr: &FeatureExpr, layer: Option<&str>) -> Result<FeatureExpr, CytoplexError> {
    let (schema, features) = (schema(), features());
    Resolver::new(&schema, &features, layer, "pbmc.cpx").resolve(expr)
}

fn col(name: &str, layer: Option<&str>) -> Result<CellExpr, CytoplexError> {
    resolve_cell(&CellExpr::col(name).unwrap(), layer)
}

fn resolved(name: &str) -> String {
    col(name, Some("log1p")).unwrap().to_string()
}

#[test]
fn short_names_resolve_to_a_column_or_a_feature_of_the_default_layer() {
    assert_eq!(resolved("CD3E"), "col('CD3E', layer='log1p')");
    assert_eq!(resolved("n_features"), "cell_column('n_features')");
    assert_eq!(
        col("CD3E", Some("counts")).unwrap().to_string(),
        "col('CD3E', layer='counts')"
    );
}

#[test]
fn full_names_resolve_by_kind() {
    assert_eq!(resolved("meta:n_features"), "cell_column('n_features')");
    assert_eq!(resolved("counts:CD3E"), "col('CD3E', layer='counts')");
    assert_eq!(resolved("pca:2"), "cell_embedding('pca', 2)");
    // A layer named `meta` holds feature `CD3E`; there is no column `CD3E`.
    assert_eq!(resolved("meta:CD3E"), "col('CD3E', layer='meta')");
    // `log1p` is a layer and an embedding; feature `1` does not exist, component 1 does.
    assert_eq!(resolved("log1p:1"), "cell_embedding('log1p', 1)");
    // The name splits at the first ':'.
    assert_eq!(resolved("counts:a:b"), "col('a:b', layer='counts')");
}

#[test]
fn resolved_kinds_come_from_the_schema() {
    let kind = |name: &str| col(name, Some("log1p")).unwrap().dtype();
    assert_eq!(kind("n_features"), ExprDtype::Numeric);
    assert_eq!(kind("stage"), ExprDtype::String);
    assert_eq!(kind("meta:cell_id"), ExprDtype::String);
    assert_eq!(kind("is_doublet"), ExprDtype::Boolean);
    assert_eq!(kind("CD3E"), ExprDtype::Numeric);
    let column = resolve_feature(&FeatureExpr::column("highly_variable"), None).unwrap();
    assert_eq!(column.dtype(), ExprDtype::Boolean);
}

fn ambiguous(error: CytoplexError) -> (String, Vec<String>) {
    match error {
        CytoplexError::AmbiguousName { name, candidates } => (name, candidates),
        other => panic!("expected CP-E201, got {other}"),
    }
}

#[test]
fn two_matches_raise_ky_e201_listing_both() {
    // Column `CD4` and feature `CD4`: no priority order.
    let error = col("CD4", Some("log1p")).unwrap_err();
    assert_eq!(error.code(), "CP-E201");
    assert!(
        error.to_string().contains("'meta:CD4', 'log1p:CD4'"),
        "{error}"
    );
    // Column `cluster` and feature `cluster` of layer `meta` share the full name.
    let (name, candidates) = ambiguous(col("meta:cluster", Some("log1p")).unwrap_err());
    assert_eq!(name, "meta:cluster");
    assert_eq!(
        candidates,
        ["meta:cluster (cell column)", "meta:cluster (feature)"]
    );
    // Feature `0` of layer `log1p` and component 0 of embedding `log1p`.
    let (_, candidates) = ambiguous(col("log1p:0", None).unwrap_err());
    assert_eq!(
        candidates,
        ["log1p:0 (feature)", "log1p:0 (embedding component)"]
    );
    // Short `cluster`: a column and a feature of the default layer.
    let (_, candidates) = ambiguous(col("cluster", Some("counts")).unwrap_err());
    assert_eq!(candidates, ["meta:cluster", "counts:cluster"]);
}

#[test]
fn short_feature_names_need_a_default_layer() {
    let error = col("CD3E", None).unwrap_err();
    assert_eq!(error.code(), "CP-E211");
    assert_eq!(
        error.to_string(),
        "CP-E211: col('CD3E') reads the default layer, but no step of the plan sets one"
    );
    assert!(
        error.hint().contains("'counts', 'log1p', 'meta'"),
        "{}",
        error.hint()
    );
    let error = resolve_cell(&CellExpr::feature_values(None, "CD3E"), None).unwrap_err();
    assert_eq!(error.code(), "CP-E211");
    let error = resolve_feature(&FeatureExpr::cell_values(None, "AAAC-1"), None).unwrap_err();
    assert_eq!(error.code(), "CP-E211");
    // A full name needs no default layer.
    assert!(col("counts:CD3E", None).is_ok());
}

#[test]
fn ambiguous_without_default_layer_marks_shared_full_names() {
    // Column `CD4` (`meta:CD4`) and feature `CD4` in layer `meta` (`meta:CD4`) collide.
    let (_, candidates) = ambiguous(col("CD4", None).unwrap_err());
    assert_eq!(
        candidates,
        [
            "meta:CD4 (cell column)",
            "counts:CD4",
            "log1p:CD4",
            "meta:CD4 (feature)"
        ]
    );
}

fn unknown(error: &CytoplexError) -> (String, String, String, String) {
    match error {
        CytoplexError::UnknownName {
            kind,
            name,
            expression,
            problem,
            ..
        } => (
            kind.clone(),
            name.clone(),
            expression.clone(),
            problem.clone(),
        ),
        other => panic!("expected CP-E210, got {other}"),
    }
}

#[test]
fn unknown_names_say_why() {
    let problem = |name: &str| unknown(&col(name, Some("log1p")).unwrap_err()).3;
    assert_eq!(
        problem("CD3"),
        "it is not a column of the cell table, a feature ID or a gene symbol"
    );
    assert_eq!(
        problem("pca"),
        "'pca' is an embedding; name one component, such as 'pca:0'"
    );
    assert_eq!(
        problem("meta:louvain"),
        "the cell table has no column 'louvain'; layer 'meta' has no feature 'louvain'"
    );
    assert_eq!(problem("counts:CD3"), "layer 'counts' has no feature 'CD3'");
    assert_eq!(problem("pca:3"), "embedding 'pca' has 3 components, 0 to 2");
    assert_eq!(
        problem("pca:01"),
        "'01' is not a component of embedding 'pca' (components are written 0, 1, 2, ...)"
    );
    assert_eq!(
        problem("loadings:0"),
        "'loadings' is not 'meta', a layer or a cell embedding"
    );
    assert_eq!(
        problem("raw:CD3E"),
        "'raw' is not 'meta', a layer or a cell embedding"
    );
    let error = col("CD3", Some("log1p")).unwrap_err();
    assert_eq!(error.code(), "CP-E210");
    assert_eq!(
        error.to_string(),
        "CP-E210: unknown name 'CD3' in col('CD3'): it is not a column of the cell \
         table, a feature ID or a gene symbol; did you mean 'CD3E', 'CD4'?"
    );
}

#[test]
fn constructor_names_are_checked() {
    let error = resolve_cell(&CellExpr::column("n_feature"), None).unwrap_err();
    assert_eq!(
        unknown(&error),
        (
            "cell column".to_owned(),
            "n_feature".to_owned(),
            "cell_column('n_feature')".to_owned(),
            "the cell table has no column with this name".to_owned()
        )
    );
    let error = resolve_cell(&CellExpr::column(""), None).unwrap_err();
    assert_eq!(unknown(&error).0, "cell column");
    let error = resolve_feature(&FeatureExpr::column("n_features"), None).unwrap_err();
    assert_eq!(unknown(&error).0, "feature column");
    // Features: unknown and empty IDs.
    for feature in ["CD3", ""] {
        let error =
            resolve_cell(&CellExpr::feature_values(None, feature), Some("log1p")).unwrap_err();
        assert_eq!(unknown(&error).0, "feature");
    }
    // Cells: empty IDs.
    let error = resolve_feature(&FeatureExpr::cell_values(None, ""), Some("log1p")).unwrap_err();
    assert_eq!(unknown(&error).0, "cell");
    // Layers named in full.
    let error = resolve_cell(
        &CellExpr::feature_values(Some("raw".to_owned()), "CD3E"),
        None,
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "CP-E109: no layer named 'raw' in the store at 'pbmc.cpx'"
    );
    let error = resolve_feature(
        &FeatureExpr::cell_values(Some(String::new()), "AAAC-1"),
        None,
    )
    .unwrap_err();
    assert_eq!(error.code(), "CP-E109");
    // Embeddings: missing, other axis, component out of range.
    let error = resolve_cell(&CellExpr::embedding("umap", 0), None).unwrap_err();
    assert_eq!(error.code(), "CP-E109");
    let error = resolve_cell(&CellExpr::embedding("loadings", 0), None).unwrap_err();
    assert_eq!(
        unknown(&error).3,
        "'loadings' is a feature embedding; read it with feature_embedding('loadings', 0)"
    );
    let error = resolve_cell(&CellExpr::embedding("pca", 3), None).unwrap_err();
    assert_eq!(
        unknown(&error),
        (
            "embedding component".to_owned(),
            "3".to_owned(),
            "cell_embedding('pca', 3)".to_owned(),
            "'pca' has 3 components, 0 to 2".to_owned()
        )
    );
    assert!(resolve_feature(&FeatureExpr::embedding("loadings", 2), None).is_ok());
}

#[test]
fn layers_are_written_in_full() {
    let expr = resolve_cell(&CellExpr::feature_values(None, "CD3E"), Some("counts")).unwrap();
    assert_eq!(
        expr.node().as_ref(),
        &ExprNode::Source(Source::FeatureValues {
            layer: Some("counts".to_owned()),
            feature_id: "CD3E".to_owned()
        })
    );
    let expr = resolve_feature(&FeatureExpr::cell_values(None, "AAAC-1"), Some("log1p")).unwrap();
    assert_eq!(expr.to_string(), "col('AAAC-1', layer='log1p')");
    // An explicit layer wins over the default; it is not a short name.
    let expr = resolve_cell(
        &CellExpr::feature_values(Some("meta".to_owned()), "CD3E"),
        Some("counts"),
    )
    .unwrap();
    assert_eq!(expr.to_string(), "col('CD3E', layer='meta')");
}

#[test]
fn operations_are_rechecked_with_resolved_kinds() {
    let column = |name: &str| CellExpr::column(name);
    // `~` on an integer column (Polars would do a bitwise not).
    let error = resolve_cell(&column("n_features").not().unwrap(), None).unwrap_err();
    assert_eq!(error.code(), "CP-E205");
    assert!(
        error.to_string().contains("a numeric expression"),
        "{error}"
    );
    // Arithmetic on a string column, `&` on a number, `.str` on a number.
    let plus = CellExpr::binary(column("cluster"), BinaryOp::Add, Literal::Int(1)).unwrap();
    assert_eq!(resolve_cell(&plus, None).unwrap_err().code(), "CP-E205");
    let and = CellExpr::binary(column("n_features"), BinaryOp::And, column("is_doublet")).unwrap();
    assert_eq!(resolve_cell(&and, None).unwrap_err().code(), "CP-E205");
    let starts = column("n_features")
        .str(StrFunction::StartsWith("1".to_owned()))
        .unwrap();
    assert_eq!(resolve_cell(&starts, None).unwrap_err().code(), "CP-E205");
    // Comparing a number with a string.
    let compare = CellExpr::binary(
        column("n_features"),
        BinaryOp::Eq,
        Literal::String("a".to_owned()),
    )
    .unwrap();
    assert_eq!(resolve_cell(&compare, None).unwrap_err().code(), "CP-E205");
    // Unknown on both sides, resolved to different kinds.
    let mixed = CellExpr::binary(column("n_features"), BinaryOp::Lt, column("cluster")).unwrap();
    assert_eq!(resolve_cell(&mixed, None).unwrap_err().code(), "CP-E205");
    // `feature` operands are rechecked the same way.
    let feature_not = CellExpr::col("n_features").unwrap().not().unwrap();
    assert_eq!(
        resolve_cell(&feature_not, None).unwrap_err().code(),
        "CP-E205"
    );
    // Kinds that fit still resolve, nested.
    let fine = CellExpr::binary(
        CellExpr::binary(column("n_features"), BinaryOp::Gt, Literal::Int(200)).unwrap(),
        BinaryOp::And,
        column("is_doublet").not().unwrap(),
    )
    .unwrap();
    let resolved = resolve_cell(&fine, None).unwrap();
    assert_eq!(resolved, fine);
    assert_eq!(resolved.dtype(), ExprDtype::Boolean);
}

#[test]
fn ordering_needs_an_ordered_categorical() {
    let column = |name: &str| CellExpr::column(name);
    let literal = || Literal::String("b".to_owned());
    for op in [BinaryOp::Lt, BinaryOp::LtEq, BinaryOp::Gt, BinaryOp::GtEq] {
        let unordered = CellExpr::binary(column("cluster"), op, literal()).unwrap();
        let error = resolve_cell(&unordered, None).unwrap_err();
        assert_eq!(error.code(), "CP-E205");
        assert!(
            error
                .to_string()
                .contains("got an unordered categorical column: cell_column('cluster')"),
            "{error}"
        );
        let reflected = CellExpr::binary(literal(), op, column("cluster")).unwrap();
        assert_eq!(
            resolve_cell(&reflected, None).unwrap_err().code(),
            "CP-E205"
        );
        assert!(
            resolve_cell(
                &CellExpr::binary(column("stage"), op, literal()).unwrap(),
                None
            )
            .is_ok()
        );
        assert!(
            resolve_cell(
                &CellExpr::binary(column("cell_id"), op, literal()).unwrap(),
                None
            )
            .is_ok()
        );
    }
    // Columns a plan computes: labels without a category count and a copy of the IDs,
    // which a store holds as an unordered `Enum` (issue 4).
    let (mut schema, features) = (schema(), features());
    for (name, dtype) in [
        ("leiden", ColumnDtype::LABELS),
        ("copied_id", ColumnDtype::String),
    ] {
        schema.cells.columns.push(ColumnSchema::new(name, dtype));
        schema.features.columns.push(ColumnSchema::new(name, dtype));
        let resolver = Resolver::new(&schema, &features, None, "pbmc.cpx");
        let cells = CellExpr::binary(column(name), BinaryOp::Lt, literal()).unwrap();
        let error = resolver.resolve(&cells).unwrap_err();
        assert_eq!(error.code(), "CP-E205");
        assert!(
            error.to_string().ends_with(&format!(
                "unordered categorical column: cell_column('{name}')"
            )),
            "{error}"
        );
        let features =
            FeatureExpr::binary(FeatureExpr::column(name), BinaryOp::Lt, literal()).unwrap();
        assert_eq!(resolver.resolve(&features).unwrap_err().code(), "CP-E205");
        let equal = CellExpr::binary(column(name), BinaryOp::Eq, literal()).unwrap();
        assert!(resolver.resolve(&equal).is_ok());
    }
    for op in [BinaryOp::Eq, BinaryOp::NotEq] {
        assert!(
            resolve_cell(
                &CellExpr::binary(column("cluster"), op, literal()).unwrap(),
                None
            )
            .is_ok()
        );
    }
    assert!(
        resolve_cell(
            &column("cluster")
                .str(StrFunction::StartsWith("T".to_owned()))
                .unwrap(),
            None
        )
        .is_ok()
    );
}

#[test]
fn resolving_twice_changes_nothing() {
    let expr = CellExpr::binary(
        CellExpr::col("CD3E").unwrap(),
        BinaryOp::Add,
        CellExpr::col("pca:0").unwrap(),
    )
    .unwrap();
    let once = resolve_cell(&expr, Some("log1p")).unwrap();
    assert_eq!(
        once.to_string(),
        "col('CD3E', layer='log1p') + cell_embedding('pca', 0)"
    );
    // The input is unchanged; a second pass (any default layer) gives the same.
    assert_eq!(expr.to_string(), "col('CD3E') + col('pca:0')");
    assert_eq!(resolve_cell(&once, Some("counts")).unwrap(), once);
    assert_eq!(resolve_cell(&once, None).unwrap(), once);
}

#[test]
fn deep_trees_resolve_without_overflow() {
    let mut expr = CellExpr::column("n_features");
    for _ in 1..cytoplex_core::MAX_EXPR_DEPTH {
        expr = CellExpr::binary(expr, BinaryOp::Add, Literal::Int(1)).unwrap();
    }
    // Both trees come back, to be dropped here: a drop recurses on the thread's own stack
    // (`MAX_EXPR_DEPTH`), and a debug build on Windows x64 needs more than 256 KiB for it.
    let handle = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || (resolve_cell(&expr, None), expr))
        .unwrap();
    let (resolved, _expr) = handle.join().unwrap();
    assert_eq!(resolved.unwrap().depth(), cytoplex_core::MAX_EXPR_DEPTH);
}
