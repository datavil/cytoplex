//! Task 3.9: feature identity. Features are indexed by ID; `gene_expression(symbol,
//! by='symbol')` resolves to the ID of the one feature with that symbol when the plan is
//! built (R6), `CP-E204` listing the IDs when several features carry it, `CP-E210` when
//! none does or the store has no usable `symbol` column.
#![allow(clippy::unwrap_used)]

use cytoplex_core::{
    AtlasSchema, BinaryOp, CellExpr, FeatureIds, Literal, RemovedFeatures, Resolver,
};
use cytoplex_error::CytoplexError;

/// A feature table with a `symbol` column (`symbol_dtype`) and two layers.
fn schema(symbol_dtype: Option<&str>) -> AtlasSchema {
    let symbol = symbol_dtype.map_or_else(String::new, |dtype| {
        format!(r#", {{"name": "symbol", {dtype}}}"#)
    });
    let text = format!(
        r#"{{
  "n_cells": 4,
  "n_features": 5,
  "tiling": {{"cell_block_size": 4096, "feature_block_size": 1024}},
  "cells": {{"columns": [{{"name": "cell_id", "dtype": "String"}}]}},
  "features": {{"columns": [{{"name": "feature_id", "dtype": "String"}}{symbol}]}},
  "layers": [
    {{"name": "counts", "dtype": "uint32", "nnz": 10}},
    {{"name": "log1p", "dtype": "float32", "nnz": 10}}
  ],
  "embeddings": [],
  "graphs": []
}}"#
    );
    serde_json::from_str(&text).unwrap()
}

const ENUM: &str = r#""dtype": "Enum", "n_categories": 3, "ordered": false"#;

/// Five features: `TBCE` twice (as in 10x GRCh38), `CD3E` once, one feature without a
/// symbol, and a feature whose ID is another feature's symbol.
fn features() -> FeatureIds {
    let ids = ["ENSG01", "ENSG02", "ENSG03", "ENSG04", "CD3E"].map(str::to_owned);
    let symbols = [
        Some("TBCE"),
        Some("CD3E"),
        Some("TBCE"),
        None,
        Some("OTHER"),
    ]
    .map(|symbol| symbol.map(str::to_owned));
    FeatureIds::new(ids).with_symbols(symbols)
}

fn resolve(
    expr: &CellExpr,
    features: &FeatureIds,
    symbol: Option<&str>,
) -> Result<String, CytoplexError> {
    let schema = schema(symbol);
    Resolver::new(&schema, features, Some("log1p"), "pbmc.cpx")
        .resolve(expr)
        .map(|resolved| resolved.to_string())
}

fn by_symbol(symbol: &str) -> CellExpr {
    CellExpr::expression_by_symbol(None, symbol)
}

#[test]
fn a_unique_symbol_resolves_to_its_feature_id_once() {
    let resolved = resolve(&by_symbol("CD3E"), &features(), Some(ENUM)).unwrap();
    // The symbol `CD3E` is feature ENSG02, not the feature whose ID is `CD3E`.
    assert_eq!(resolved, "gene_expression('ENSG02', layer='log1p')");
    let layered = CellExpr::expression_by_symbol(Some("counts".to_owned()), "CD3E");
    assert_eq!(
        layered.to_string(),
        "gene_expression('CD3E', layer='counts', by='symbol')"
    );
    assert_eq!(
        resolve(&layered, &features(), Some(ENUM)).unwrap(),
        "gene_expression('ENSG02', layer='counts')"
    );
    // By ID, `CD3E` is the feature with that ID.
    let by_id = CellExpr::expression(None, "CD3E");
    assert_eq!(
        resolve(&by_id, &features(), Some(ENUM)).unwrap(),
        "gene_expression('CD3E', layer='log1p')"
    );
}

#[test]
fn a_resolved_symbol_is_idempotent_and_inside_operations() {
    let expr = CellExpr::binary(by_symbol("CD3E"), BinaryOp::Gt, Literal::Int(1)).unwrap();
    assert_eq!(expr.to_string(), "gene_expression('CD3E', by='symbol') > 1");
    let schema = schema(Some(ENUM));
    let features = features();
    let resolver = Resolver::new(&schema, &features, Some("log1p"), "pbmc.cpx");
    let once = resolver.resolve(&expr).unwrap();
    assert_eq!(
        once.to_string(),
        "gene_expression('ENSG02', layer='log1p') > 1"
    );
    assert_eq!(resolver.resolve(&once).unwrap(), once);
}

#[test]
fn a_duplicate_symbol_is_ky_e204_listing_the_feature_ids_in_table_order() {
    let error = resolve(&by_symbol("TBCE"), &features(), Some(ENUM)).unwrap_err();
    assert_eq!(error.code(), "CP-E204");
    assert_eq!(
        error,
        CytoplexError::AmbiguousSymbol {
            symbol: "TBCE".to_owned(),
            feature_ids: vec!["ENSG01".to_owned(), "ENSG03".to_owned()],
        }
    );
    let text = error.to_string();
    assert!(text.contains("symbol 'TBCE' matches more than one feature: 'ENSG01', 'ENSG03'"));
}

fn assert_unknown_symbol(error: &CytoplexError, symbol: &str, problem: &str) {
    let CytoplexError::UnknownName {
        kind,
        name,
        problem: got,
        ..
    } = error
    else {
        panic!("expected CP-E210, got {error}");
    };
    assert_eq!(kind, "gene symbol");
    assert_eq!(name, symbol);
    assert!(got.contains(problem), "{got}");
}

#[test]
fn an_unknown_symbol_is_ky_e210_and_matching_is_exact() {
    for symbol in ["cd3e", "CD3", "", "ENSG02", " CD3E"] {
        let error = resolve(&by_symbol(symbol), &features(), Some(ENUM)).unwrap_err();
        assert_unknown_symbol(&error, symbol, "no feature of the store has this symbol");
    }
}

#[test]
fn a_store_without_symbols_says_why() {
    let no_symbols = FeatureIds::new(["ENSG01", "CD3E"].map(str::to_owned));
    let error = resolve(&by_symbol("CD3E"), &no_symbols, None).unwrap_err();
    assert_unknown_symbol(&error, "CD3E", "the feature table has no 'symbol' column");
    let error = resolve(&by_symbol("CD3E"), &no_symbols, Some(r#""dtype": "Int64""#)).unwrap_err();
    assert_unknown_symbol(
        &error,
        "CD3E",
        "'symbol' column is Int64, not a string (Enum) column",
    );
}

#[test]
fn a_removed_feature_named_by_symbol_is_ky_e203() {
    let schema = schema(Some(ENUM));
    let features = features();
    let mut removed = RemovedFeatures::new();
    removed.insert(["ENSG02".to_owned()], "select_features");
    let error = Resolver::new(&schema, &features, Some("log1p"), "pbmc.cpx")
        .with_removed_features(&removed)
        .resolve(&by_symbol("CD3E"))
        .unwrap_err();
    assert_eq!(error.code(), "CP-E203");
}

#[test]
fn without_a_default_layer_a_symbol_read_is_ky_e211() {
    let schema = schema(Some(ENUM));
    let features = features();
    let error = Resolver::new(&schema, &features, None, "pbmc.cpx")
        .resolve(&by_symbol("CD3E"))
        .unwrap_err();
    assert_eq!(error.code(), "CP-E211");
}

#[test]
fn symbols_are_held_per_feature_in_table_order() {
    let features = features();
    assert!(features.has_symbols());
    assert_eq!(features.with_symbol("TBCE"), ["ENSG01", "ENSG03"]);
    assert!(features.with_symbol("missing").is_empty());
    assert_eq!(format!("{features:?}"), "FeatureIds(5 features, 3 symbols)");
    // Too few symbols: the rest have none; too many: the extra ones are ignored.
    let short = FeatureIds::new(["A", "B"].map(str::to_owned)).with_symbols([Some("X".to_owned())]);
    assert_eq!(short.with_symbol("X"), ["A"]);
    let long = FeatureIds::new(["A"].map(str::to_owned))
        .with_symbols([Some("X".to_owned()), Some("X".to_owned())]);
    assert_eq!(long.with_symbol("X"), ["A"]);
    assert!(!FeatureIds::new(["A".to_owned()]).has_symbols());
}

/// `feature(name)` resolved with `default_layer` and `chain_layer`, as text.
fn feature(
    name: &str,
    default_layer: Option<&str>,
    chain_layer: Option<&str>,
) -> Result<String, CytoplexError> {
    let schema = schema(Some(ENUM));
    let features = features();
    Resolver::new(&schema, &features, default_layer, "pbmc.cpx")
        .with_chain_layer(chain_layer)
        .resolve(&CellExpr::feature(name).unwrap())
        .map(|resolved| resolved.to_string())
}

#[test]
fn a_short_name_matches_a_unique_symbol() {
    let resolved = feature("OTHER", Some("log1p"), None).unwrap();
    assert_eq!(resolved, "gene_expression('CD3E', layer='log1p')");
    // A feature ID comes before a symbol: `CD3E` is the feature of that ID, not ENSG02.
    let resolved = feature("CD3E", Some("log1p"), None).unwrap();
    assert_eq!(resolved, "gene_expression('CD3E', layer='log1p')");
    // A repeated symbol lists its features rather than choose one.
    let error = feature("TBCE", Some("log1p"), None).unwrap_err();
    assert_eq!(error.code(), "CP-E204");
    assert!(error.to_string().contains("ENSG01") && error.to_string().contains("ENSG03"));
}

#[test]
fn a_symbol_does_not_shadow_a_cell_column() {
    let mut schema = schema(Some(ENUM));
    let column = serde_json::from_str(r#"{"name": "OTHER", "dtype": "Float32"}"#).unwrap();
    schema.cells.columns.push(column);
    let features = features();
    let resolved = Resolver::new(&schema, &features, Some("log1p"), "pbmc.cpx")
        .resolve(&CellExpr::feature("OTHER").unwrap())
        .unwrap();
    assert_eq!(resolved.to_string(), "cell_column('OTHER')");
}

#[test]
fn a_feature_read_without_a_default_layer_uses_the_chain_layer() {
    for name in ["OTHER", "CD3E"] {
        let resolved = feature(name, None, Some("log1p")).unwrap();
        assert_eq!(resolved, "gene_expression('CD3E', layer='log1p')");
    }
    // The default layer, set by the user, comes first.
    let resolved = feature("OTHER", Some("counts"), Some("log1p")).unwrap();
    assert_eq!(resolved, "gene_expression('CD3E', layer='counts')");
    let schema = schema(Some(ENUM));
    let features = features();
    let resolved = Resolver::new(&schema, &features, None, "pbmc.cpx")
        .with_chain_layer(Some("log1p"))
        .resolve(&by_symbol("CD3E"))
        .unwrap();
    assert_eq!(
        resolved.to_string(),
        "gene_expression('ENSG02', layer='log1p')"
    );
    // With neither, the user names the layer.
    assert_eq!(feature("OTHER", None, None).unwrap_err().code(), "CP-E211");
}
