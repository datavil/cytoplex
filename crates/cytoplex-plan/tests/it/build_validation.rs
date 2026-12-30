//! Task 4.2 Done when: every `CP-E2xx` error fires from a plan that has read no data.
//!
//! The plan cannot read data: cytoplex-plan does not depend on cytoplex-store, and a scan holds
//! only the schema and feature IDs the caller read for it (`schema.json` and the ID column
//! of `features.parquet`, metadata). So every error below is raised with zero matrix reads.
//! `tests/test_build_validation.py` shows the same from Python on a real store that is
//! deleted right after the scan.
//!
//! Each `CP-E2xx` code of the registry has a case here, raised while a plan is built
//! (a step's arguments, the names and types its expressions resolve to), or, for the
//! few that only Python can make (a Rust type rules them out), a reason and the Python
//! case. A new `CP-E2xx` code fails this test until it gets one. Then the name rules of
//! format.md that steps now check (§2.1 members, §5.6 columns).
#![allow(clippy::unwrap_used)]

use std::collections::BTreeSet;
use std::sync::Arc;

use cytoplex_core::{BinaryOp, CellExpr, FeatureExpr, FeatureIds, Literal};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{
    ChainStep, Cluster, ClusterMethod, HvgFlavor, Metric, NeighborSearch, Neighbors, Plan, Sink,
};

const SCHEMA: &str = r#"{
  "n_cells": 4,
  "n_features": 3,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [
    {"name": "cell_id", "dtype": "String"},
    {"name": "n_features", "dtype": "UInt32", "lineage": {"layer": "counts", "node": "n3"}},
    {"name": "CD3E", "dtype": "Float32"},
    {"name": "batch", "dtype": "Enum", "n_categories": 2, "ordered": false},
    {"name": "score", "dtype": "Int32"}
  ]},
  "features": {"columns": [
    {"name": "feature_id", "dtype": "String"},
    {"name": "symbol", "dtype": "Enum", "n_categories": 2, "ordered": false},
    {"name": "highly_variable", "dtype": "Boolean"}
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
    {"name": "connectivities", "axis": "cells", "dtype": "float32", "nnz": 6}
  ]
}"#;

/// 4 cells, features `G1`, `G2` (both symbol `TBCE`) and `CD3E`; cell column `CD3E` too.
fn scan() -> Arc<Plan> {
    let feature_ids = FeatureIds::new(["G1", "G2", "CD3E"].map(str::to_owned)).with_symbols([
        Some("TBCE".to_owned()),
        Some("TBCE".to_owned()),
        Some("CD3".to_owned()),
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

fn neighbors(key: Option<&str>) -> Neighbors {
    Neighbors {
        embedding: "X_pca".to_owned(),
        n_components: None,
        n_neighbors: 3,
        metric: Metric::Euclidean,
        search: NeighborSearch::Exact,
        seed: 0,
        key: key.map(str::to_owned),
    }
}

fn leiden(into: &str) -> Cluster {
    Cluster {
        restrict_to: None,
        n_iterations: None,
        method: ClusterMethod::Leiden,
        graph: "connectivities".to_owned(),
        resolution: 1.0,
        seed: 0,
        into: into.to_owned(),
    }
}

fn error<T: std::fmt::Debug>(result: Result<T, CytoplexError>) -> CytoplexError {
    result.unwrap_err()
}

/// One `CP-E2xx` error per code, each from building a plan or an expression for one.
fn plan_build_errors() -> Vec<CytoplexError> {
    let column = CellExpr::column;
    vec![
        // A short name that is a cell column and a feature of the default layer.
        error(
            layered().filter_cells(
                &CellExpr::binary(
                    CellExpr::col("CD3E").unwrap(),
                    BinaryOp::Gt,
                    Literal::Float(1.0),
                )
                .unwrap(),
            ),
        ),
        // A feature left out by a selection, read later.
        error(
            layered()
                .select_features(["G1".to_owned()])
                .unwrap()
                .with_cells([("x".to_owned(), CellExpr::feature_values(None, "CD3E"))]),
        ),
        // A symbol two features carry.
        error(layered().with_cells([(
            "x".to_owned(),
            CellExpr::col_by_symbol(None, "TBCE").unwrap(),
        )])),
        // A filter predicate that resolves to a number, not a boolean.
        error(scan().filter_cells(&column("score"))),
        // An expression deeper than cytoplex builds.
        error((0..1000).try_fold(column("score"), |expr, _| {
            CellExpr::binary(expr, BinaryOp::Add, Literal::Int(1))
        })),
        // A feature name that cannot name anything.
        error(CellExpr::col("log1p:")),
        // A name the plan does not have.
        error(scan().filter_features(&FeatureExpr::column("highly_variabel"))),
        // A feature read from the default layer of a plan that has none.
        error(scan().with_cells([("x".to_owned(), CellExpr::feature_values(None, "G1"))])),
        // `.recompute()` on something other than a column read.
        error(
            CellExpr::binary(column("n_features"), BinaryOp::Add, Literal::Int(1))
                .and_then(|expr| expr.recompute()),
        ),
        // A step argument out of range.
        error(layered().pca(None, "pca", 0, 0, None)),
        // A step after the sink.
        error(
            layered()
                .sink(Sink::Zarr {
                    path: "out.cpx".to_owned(),
                })
                .unwrap()
                .log1p(None, "log1p"),
        ),
        // Plan JSON that breaks its format (task 4.3): the plan is not built.
        error(Plan::from_json(
            r#"{"format":"cytoplex-plan","version":2,"nodes":[]}"#,
        )),
        // Plan JSON of a version this cytoplex does not read.
        error(Plan::from_json(
            r#"{"format":"cytoplex-plan","version":1,"nodes":[]}"#,
        )),
        // A peek at a cell table that needs a layer (task 8.3): refused before a read.
        error(
            scan()
                .with_cells([(
                    "x".to_owned(),
                    CellExpr::feature_values(Some("counts".to_owned()), "G1"),
                )])
                .and_then(|plan| plan.peek_output()),
        ),
        // A step without `into` whose default name the plan has (task 7.10).
        error(layered().into_or_default(ChainStep::Log1p, None)),
    ]
}

/// Codes only another layer raises, most as the Rust types rule the mistake out.
const PYTHON_ONLY: [(&str, &str); 10] = [
    (
        "CP-E202",
        "CellExpr and FeatureExpr are distinct Rust types; Python: cell_column(...) & feature_column(...)",
    ),
    (
        "CP-E206",
        "Rust has no truth value of an expression; Python: bool(cell_column(...) > 1)",
    ),
    (
        "CP-E209",
        "a component is a u64 in Rust; Python: cell_embedding('X_pca', -1)",
    ),
    (
        "CP-E212",
        "Rust has no None literal; Python: cell_column(...) == None",
    ),
    (
        "CP-E214",
        "`by` is a Rust function choice; Python: col(..., by='name')",
    ),
    (
        "CP-E221",
        "`shape` is a Python property; Python: scan(store).filter(...).shape",
    ),
    (
        "CP-E222",
        "raised by `Plan::infer_axis`, before a step is built; covered in cytoplex-core's col_axes.rs",
    ),
    (
        "CP-E223",
        "Rust has one method per axis; Python: scan(store).filter(cell_column(...), axis='features')",
    ),
    (
        "CP-E224",
        "needs a reference store; covered in transfer_labels.rs",
    ),
    (
        "CP-E225",
        "raised by cytoplex-exec, which reads the reference; Python: transfer_labels(...)",
    ),
];

#[test]
fn every_ky_e2xx_code_fires_while_the_plan_is_built() {
    let registered: BTreeSet<&str> = CytoplexError::CODES
        .into_iter()
        .filter(|code| code.starts_with("CP-E2"))
        .collect();
    let mut covered = BTreeSet::new();
    for error in plan_build_errors() {
        let code = error.code();
        assert!(code.starts_with("CP-E2"), "{code}: {error}");
        assert!(covered.insert(code), "{code} has two cases");
    }
    for (code, reason) in PYTHON_ONLY {
        assert!(!reason.is_empty());
        assert!(covered.insert(code), "{code} is raised from Rust too");
    }
    assert_eq!(covered, registered, "every CP-E2xx code needs a case");
}

#[test]
fn errors_name_the_step_and_the_fix() {
    let errors = plan_build_errors();
    let text = |code: &str| {
        errors
            .iter()
            .find(|error| error.code() == code)
            .unwrap()
            .to_string()
    };
    assert!(text("CP-E201").contains("'meta:CD3E'"));
    assert!(text("CP-E203").contains("'select_features'"));
    assert!(text("CP-E204").contains("'G1', 'G2'"));
    assert!(text("CP-E205").contains("'filter_cells' needs"));
    assert!(text("CP-E210").contains("'highly_variabel'"));
    assert!(text("CP-E215").contains("pca(..., n_components=0)"));
    assert!(text("CP-E216").contains("'log1p' cannot follow 'sink_zarr'"));
}

// --- Name rules of format.md, checked when a step names what it writes -----------

fn refused(result: Result<Arc<Plan>, CytoplexError>) -> String {
    let error = result.unwrap_err();
    assert_eq!(error.code(), "CP-E215", "{error}");
    format!("{error}\n{}", error.hint())
}

#[test]
fn new_layer_names_follow_the_member_rules() {
    let plan = layered();
    let message = refused(plan.log1p(None, "log/1p"));
    assert!(message.contains("log1p(..., into='log/1p') is invalid: character '/'"));
    assert!(message.contains("1 to 64 characters"));
    assert!(refused(plan.log1p(None, "")).contains("the name is empty"));
    assert!(refused(plan.log1p(None, &"a".repeat(65))).contains("65 bytes"));
    assert!(refused(plan.normalize_total(None, None, ".hidden")).contains("starts with"));
    assert!(refused(plan.scale(None, "__x", true, None)).contains("starts with"));
    assert!(refused(plan.scale(None, "Con.txt", true, None)).contains("Windows device"));
    // Case-insensitive clash with another layer; an equal name replaces it.
    let message = refused(plan.log1p(None, "Log1P"));
    assert!(message.contains("layer 'Log1P' differs from the plan's layer 'log1p' only in case"));
    assert!(message.contains("pass 'log1p' (to replace that layer) or a name"));
    plan.log1p(None, "log1p").unwrap();
    plan.log1p(None, "a".repeat(64).as_str()).unwrap();
    // A layer may share a name with an embedding or a graph (format.md §2.1).
    plan.log1p(None, "x_pca").unwrap();
    // A layer added upstream counts.
    let added = plan.log1p(None, "norm").unwrap();
    assert!(refused(added.scale(None, "NORM", true, None)).contains("'norm'"));
}

#[test]
fn derived_member_names_are_checked_too() {
    let plan = layered();
    // `<into>_loadings` would be 66 bytes.
    let message = refused(plan.pca(None, &"p".repeat(57), 2, 0, None));
    assert!(message.contains(&format!("the embedding name '{}_loadings'", "p".repeat(57))));
    plan.pca(None, &"p".repeat(55), 2, 0, None).unwrap();
    assert!(refused(plan.pca(None, "x_PCA", 2, 0, None)).contains("'X_pca'"));
    // Cell and feature embeddings share one group.
    assert!(refused(plan.pca(None, "pcs", 2, 0, None)).contains("embedding 'pcs' differs"));
    let graphs = scan().neighbors(neighbors(None)).unwrap();
    assert!(refused(graphs.neighbors(neighbors(Some("a b")))).contains("'a b_distances'"));
    assert!(refused(scan().neighbors(neighbors(Some("")))).contains("never empty"));
    let keyed = scan().neighbors(neighbors(Some("umap"))).unwrap();
    let message = refused(keyed.neighbors(neighbors(Some("UMAP"))));
    assert!(
        message.contains("graph 'UMAP_distances' differs from the plan's graph 'umap_distances'")
    );
}

#[test]
fn new_column_names_follow_the_column_rules() {
    let plan = layered();
    let score = CellExpr::column("score");
    let message = refused(plan.with_cells([("meta:x".to_owned(), score.clone())]));
    assert!(message.contains("with_cells(..., name='meta:x') is invalid: ':' is not allowed"));
    assert!(refused(plan.with_cells([(String::new(), score.clone())])).contains("never empty"));
    assert!(refused(plan.with_cells([("cell_id".to_owned(), score.clone())])).contains("reserved"));
    // Either ID name in either table: the store writer refuses both (format.md §5.2).
    assert!(
        refused(plan.with_cells([("feature_id".to_owned(), score.clone())])).contains("reserved")
    );
    let hvg = FeatureExpr::column("highly_variable");
    assert!(refused(plan.with_features([("symbol".to_owned(), hvg.clone())])).contains("reserved"));
    assert!(
        refused(plan.with_cells([("x".to_owned(), score.clone()), ("x".to_owned(), score)]))
            .contains("written twice")
    );
    let graphs = plan.neighbors(neighbors(None)).unwrap();
    assert!(refused(graphs.cluster(leiden("leiden:1"))).contains("leiden(..., into='leiden:1')"));
    assert!(refused(graphs.cluster(leiden("cell_id"))).contains("reserved"));
    // Column names are free text otherwise (format.md §5.6), unlike member names.
    graphs.cluster(leiden("leiden res 1.0/é")).unwrap();
    plan.highly_variable_genes(None, HvgFlavor::Seurat, None, None)
        .unwrap();
}

/// `n_iterations` is at least 1, and Louvain has none (issue #115).
#[test]
fn a_limit_on_iterations_is_checked() {
    let plan = scan().neighbors(neighbors(None)).unwrap();
    let refused = |method, n_iterations| {
        let params = Cluster {
            method,
            n_iterations,
            ..leiden("out")
        };
        plan.cluster(params)
            .err()
            .map(|error| error.code().to_owned())
    };
    assert_eq!(refused(ClusterMethod::Leiden, Some(1)), None);
    assert_eq!(refused(ClusterMethod::Louvain, None), None);
    for (method, limit) in [(ClusterMethod::Leiden, 0), (ClusterMethod::Louvain, 3)] {
        assert_eq!(refused(method, Some(limit)).as_deref(), Some("CP-E215"));
    }
}
