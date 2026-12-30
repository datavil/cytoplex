//! Task 4.3 Done when: the plan JSON round trip is exact for every plan in the test suite.
//!
//! Exact means: `Plan::from_json(plan.to_json())` equals `plan` node for node, has the
//! same node IDs and output schemas, and writes the same text again. Checked on
//! (1) one corpus holding every plan shape the cytoplex-plan tests build: every node kind,
//! every operation variant and optional argument, every expression form (leaves of each
//! source, every operator, literals of each kind including non-finite and extreme
//! floats, shared and 1000-level-deep trees, literal-only subtrees), stale-column
//! recomputes, removed features, long chains, Unicode names; (2) random chains of random
//! steps with random expressions (proptest), each step kept only when its builder
//! accepts it. Then the format (version, IDs, `method` names) and every refusal:
//! `CP-E218` for another version, `CP-E217` for broken text, and the builders' own
//! errors for text edited into an invalid plan.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use cytoplex_core::{
    BinaryOp, CellExpr, Expr, ExprAxis, FeatureExpr, FeatureIds, FeatureQcMetric, FileStamp,
    H5adScan, Literal, NullTest, OnDuplicateIds, StrFunction,
};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{
    AmbientRna, AnnotateCellTypes, CellCycle, CellTypeModel, CellTypeScores, ClrPer, Cluster,
    ClusterMethod, CountTarget, Diffmap, Dpt, Dsb, GeneSet, GeneSetMethod, GivenValues, HvgFlavor,
    LabelReference, Metric, NeighborSearch, Neighbors, PLAN_JSON_VERSION, PearsonResiduals, Plan,
    ReferenceScaling, RestrictTo, SampleSize, ScoreGeneSets, ScoreGenes, Scrublet, Sink,
    TransferLabels, Tsne, TsneInit, Umap, UmapInit, Velocity, VelocityMoments, WeightedNeighbors,
    WithEmbedding,
};
use proptest::prelude::*;
use serde_json::Value;

const SCHEMA: &str = r#"{
  "n_cells": 4,
  "n_features": 3,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [
    {"name": "cell_id", "dtype": "String"},
    {"name": "n_features", "dtype": "UInt32", "lineage": {"layer": "counts", "node": "n3"}},
    {"name": "total", "dtype": "Float32", "lineage": {"layer": "log1p", "node": "n4"}},
    {"name": "batch", "dtype": "Enum", "n_categories": 2, "ordered": false},
    {"name": "stage", "dtype": "Enum", "n_categories": 3, "ordered": true},
    {"name": "score", "dtype": "Int32"},
    {"name": "flag", "dtype": "Boolean"}
  ]},
  "features": {"columns": [
    {"name": "feature_id", "dtype": "String"},
    {"name": "symbol", "dtype": "Enum", "n_categories": 2, "ordered": false},
    {"name": "highly_variable", "dtype": "Boolean"},
    {"name": "n_cells", "dtype": "UInt32", "lineage": {"layer": "counts", "node": "n5"}},
    {"name": "mean", "dtype": "Float64"}
  ]},
  "layers": [
    {"name": "counts", "dtype": "uint32", "nnz": 7},
    {"name": "log1p", "dtype": "float32", "nnz": 18446744073709551615}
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

/// 4 cells; features `G1` and `G2` share the symbol `TBCE`, `G3` is `CD3E`.
fn scan() -> Arc<Plan> {
    let feature_ids = FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned)).with_symbols([
        Some("TBCE".to_owned()),
        Some("TBCE".to_owned()),
        Some("CD3E".to_owned()),
    ]);
    Plan::scan(
        "s3://bucket/pbmc \"3k\".cpx",
        serde_json::from_str(SCHEMA).unwrap(),
        feature_ids,
    )
}

/// The same store without symbols, one feature without a symbol, and `.h5ad` files.
fn scans() -> Vec<Arc<Plan>> {
    let schema = || serde_json::from_str(SCHEMA).unwrap();
    let ids = || FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned));
    vec![
        scan(),
        Plan::scan("pbmc.cpx", schema(), ids()),
        Plan::scan(
            "ünïcode/路径.cpx",
            schema(),
            ids().with_symbols([None, Some("TBCE".to_owned()), None]),
        ),
        // An `.h5ad` file with the default options, and with others (task 2.10).
        Plan::scan_h5ad("pbmc.h5ad", schema(), ids(), Some(H5adScan::default())),
        Plan::scan_h5ad(
            "pbmc.h5ad",
            schema(),
            ids(),
            Some(H5adScan {
                layer: "umis".to_owned(),
                on_duplicate_ids: OnDuplicateIds::Suffix,
                raw_layer: Some("counts".to_owned()),
                symbol: Some("feature_name".to_owned()),
                file: Some(FileStamp {
                    bytes: 1 << 40,
                    modified_ns: Some(1_797_206_400_123_456_789),
                }),
            }),
        ),
        Plan::scan_h5ad(
            "pbmc.h5ad",
            schema(),
            ids(),
            Some(H5adScan {
                file: Some(FileStamp {
                    bytes: 0,
                    modified_ns: None,
                }),
                ..H5adScan::default()
            }),
        ),
    ]
}

fn layered() -> Arc<Plan> {
    scan().with_default_layer("log1p").unwrap()
}

fn cell(name: &str) -> CellExpr {
    CellExpr::column(name)
}

fn feature(name: &str) -> FeatureExpr {
    FeatureExpr::column(name)
}

fn bin<A: ExprAxis>(
    left: impl Into<cytoplex_core::Operand<A>>,
    op: BinaryOp,
    right: impl Into<cytoplex_core::Operand<A>>,
) -> Expr<A> {
    Expr::binary(left, op, right).unwrap()
}

fn neighbors(key: Option<&str>) -> Neighbors {
    Neighbors {
        embedding: "X_pca".to_owned(),
        n_components: None,
        n_neighbors: 15,
        metric: Metric::Euclidean,
        search: NeighborSearch::Exact,
        seed: 0,
        key: key.map(str::to_owned),
    }
}

fn cluster(method: ClusterMethod, graph: &str, into: &str) -> Cluster {
    Cluster {
        restrict_to: None,
        n_iterations: None,
        method,
        graph: graph.to_owned(),
        resolution: 1.0,
        seed: 0,
        into: into.to_owned(),
    }
}

/// Cell predicates covering every leaf, operator and literal form.
fn cell_predicates() -> Vec<CellExpr> {
    let floats = [
        0.0,
        -0.0,
        0.1 + 0.2,
        1e-308,
        5e-324,
        f64::MAX,
        f64::MIN,
        f64::EPSILON,
        std::f64::consts::PI,
        1e21,
        123_456_789.123_456_79,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut predicates = vec![
        bin(cell("score"), BinaryOp::Gt, Literal::Int(1)),
        bin(cell("score"), BinaryOp::GtEq, Literal::Int(i64::MIN)),
        bin(cell("score"), BinaryOp::LtEq, Literal::Int(i64::MAX)),
        bin(cell("flag"), BinaryOp::Eq, Literal::Boolean(false)),
        cell("flag"),
        bin(
            cell("batch"),
            BinaryOp::NotEq,
            Literal::String("b \"1\"\n\\ ✓".to_owned()),
        ),
        bin(
            cell("stage"),
            BinaryOp::Lt,
            Literal::String("late".to_owned()),
        ),
        cell("cell_id")
            .str(StrFunction::StartsWith("AAA".to_owned()))
            .unwrap(),
        cell("cell_id")
            .str(StrFunction::EndsWith("-1".to_owned()))
            .unwrap(),
        cell("batch").null_test(NullTest::IsNull).unwrap(),
        // Issue 81.
        cell("batch")
            .is_in(["a\"'\n", "✓"].map(|value| Literal::String(value.to_owned())))
            .unwrap(),
        cell("score")
            .is_in([Literal::Int(i64::MIN), Literal::Float(0.1)])
            .unwrap(),
        cell("flag").is_in([]).unwrap(),
        cell("batch")
            .replace([("a".to_owned(), "b\n".to_owned())])
            .unwrap()
            .is_in([Literal::String("b\n".to_owned())])
            .unwrap(),
        cell("score").null_test(NullTest::IsNotNull).unwrap(),
        cell("flag").not().unwrap(),
        bin(
            bin(cell("flag"), BinaryOp::And, cell("flag").not().unwrap()),
            BinaryOp::Or,
            bin(cell("score"), BinaryOp::Lt, Literal::Int(3)),
        ),
        bin(
            bin(
                bin(cell("score"), BinaryOp::Add, Literal::Int(1)),
                BinaryOp::Mul,
                bin(cell("total"), BinaryOp::Sub, Literal::Float(0.5)),
            ),
            BinaryOp::Div,
            Literal::Int(2),
        )
        .null_test(NullTest::IsNotNull)
        .unwrap(),
        bin(
            CellExpr::feature_values(None, "G3"),
            BinaryOp::Gt,
            Literal::Float(0.5),
        ),
        bin(
            CellExpr::feature_values(Some("counts".to_owned()), "G1"),
            BinaryOp::Gt,
            Literal::Int(0),
        ),
        bin(
            CellExpr::col_by_symbol(None, "CD3E").unwrap(),
            BinaryOp::Gt,
            Literal::Int(0),
        ),
        bin(CellExpr::col("G3").unwrap(), BinaryOp::Gt, Literal::Int(0)),
        bin(
            CellExpr::col("counts:G2").unwrap(),
            BinaryOp::Gt,
            Literal::Int(0),
        ),
        bin(
            CellExpr::col("meta:score").unwrap(),
            BinaryOp::Gt,
            Literal::Int(0),
        ),
        bin(
            CellExpr::col("X_pca:2").unwrap(),
            BinaryOp::Gt,
            Literal::Int(0),
        ),
        bin(
            CellExpr::embedding("X_pca", 0),
            BinaryOp::Lt,
            Literal::Float(-1.5),
        ),
        // A literal-only subtree on the left.
        bin(
            bin(Literal::Int(1), BinaryOp::Add, Literal::Float(2.5)),
            BinaryOp::Lt,
            cell("total"),
        ),
    ];
    predicates.extend(
        floats
            .into_iter()
            .map(|value| bin(cell("total"), BinaryOp::Gt, Literal::Float(value))),
    );
    // A subtree shared by both sides, and a tree 1000 levels deep.
    let shared = bin(cell("score"), BinaryOp::Gt, Literal::Int(1));
    predicates.push(bin(shared.clone(), BinaryOp::And, shared));
    let mut deep = cell("score");
    while deep.depth() < cytoplex_core::MAX_EXPR_DEPTH - 1 {
        deep = bin(deep, BinaryOp::Add, Literal::Int(1));
    }
    predicates.push(bin(deep, BinaryOp::Gt, Literal::Int(0)));
    predicates
}

fn feature_predicates() -> Vec<FeatureExpr> {
    vec![
        feature("highly_variable"),
        bin(feature("mean"), BinaryOp::GtEq, Literal::Float(0.0125)),
        bin(
            feature("symbol"),
            BinaryOp::Eq,
            Literal::String("CD3E".to_owned()),
        ),
        feature("feature_id")
            .str(StrFunction::StartsWith("MT-".to_owned()))
            .unwrap()
            .not()
            .unwrap(),
        bin(
            FeatureExpr::cell_values(None, "AAAC-1"),
            BinaryOp::Gt,
            Literal::Int(0),
        ),
        bin(
            FeatureExpr::cell_values(Some("counts".to_owned()), "細胞"),
            BinaryOp::Gt,
            Literal::Int(0),
        ),
        bin(
            FeatureExpr::embedding("PCs", 1),
            BinaryOp::Gt,
            Literal::Float(0.0),
        ),
        feature("mean").null_test(NullTest::IsNull).unwrap(),
        // Task 6.13: per-feature QC metrics and `log1p`.
        bin(
            FeatureExpr::qc(None, FeatureQcMetric::CellsDetected),
            BinaryOp::GtEq,
            Literal::Int(3),
        ),
        bin(
            FeatureExpr::qc(Some("counts".to_owned()), FeatureQcMetric::TotalCounts)
                .log1p()
                .unwrap(),
            BinaryOp::Gt,
            bin(
                FeatureExpr::qc(Some("counts".to_owned()), FeatureQcMetric::MeanCounts),
                BinaryOp::Add,
                FeatureExpr::qc(Some("counts".to_owned()), FeatureQcMetric::PercentDropout),
            ),
        ),
        bin(
            feature("mean").log1p().unwrap(),
            BinaryOp::Lt,
            Literal::Float(1.0),
        ),
    ]
}

/// Every plan shape the cytoplex-plan tests build, and more.
fn corpus() -> Vec<Arc<Plan>> {
    let mut plans = scans();
    let base = layered();
    plans.push(Arc::clone(&base));
    for predicate in cell_predicates() {
        plans.push(base.filter_cells(&predicate).unwrap());
    }
    for predicate in feature_predicates() {
        plans.push(base.filter_features(&predicate).unwrap());
    }
    // Stale columns recomputed, removed features, both axes changed.
    let filtered = base.filter_features(&feature("highly_variable")).unwrap();
    plans.push(
        filtered
            .filter_cells(&bin(
                cell("n_features").recompute().unwrap(),
                BinaryOp::Gt,
                Literal::Int(1),
            ))
            .unwrap(),
    );
    let selected = base
        .select_features(["G3".to_owned(), "G1".to_owned()])
        .unwrap();
    plans.push(Arc::clone(&selected));
    plans.push(
        selected
            .filter_cells(&bin(
                CellExpr::col_by_symbol(None, "TBCE").unwrap(),
                BinaryOp::Gt,
                Literal::Int(0),
            ))
            .unwrap(),
    );
    plans.push(
        base.take_cells(["AAAC-1".to_owned(), "c\"2\"".to_owned()])
            .unwrap(),
    );
    plans.push(
        base.take_cells(["c1".to_owned()])
            .unwrap()
            .with_features([(
                "n_cells".to_owned(),
                feature("n_cells").recompute().unwrap(),
            )])
            .unwrap(),
    );
    // Layers.
    for target_sum in [
        None,
        Some(1e4),
        Some(0.1 + 0.2),
        Some(f64::from(f32::MIN_POSITIVE)),
    ] {
        plans.push(
            scan()
                .normalize_total(target_sum, Some("counts"), "normalized")
                .unwrap(),
        );
    }
    plans.push(base.normalize_total(Some(1e4), None, "log1p").unwrap());
    plans.push(base.log1p(Some("counts"), "logged").unwrap());
    plans.push(base.log1p(None, "log1p").unwrap());
    for zero_center in [true, false] {
        for max_value in [None, Some(10.0), Some(1e-300)] {
            plans.push(base.scale(None, "scaled", zero_center, max_value).unwrap());
        }
    }
    // Pearson residuals (issue #40); an infinite theta or clip has no form in JSON and is
    // held as the largest float.
    for (theta, clip) in [
        (100.0, None),
        (f64::INFINITY, Some(f64::INFINITY)),
        (1e-300, Some(0.0)),
    ] {
        let residuals = PearsonResiduals::new("test", theta, clip).unwrap();
        plans.push(
            base.normalize_pearson_residuals(Some("counts"), "residuals", theta, clip)
                .unwrap(),
        );
        for batch_key in [None, Some("batch")] {
            plans.push(
                base.highly_variable_genes_of(
                    Some("counts"),
                    HvgFlavor::PearsonResiduals,
                    Some(2),
                    batch_key,
                    Some(residuals),
                )
                .unwrap(),
            );
        }
    }
    for keys in [&["total", "flag"][..], &["batch"]] {
        let keys: Vec<String> = keys.iter().map(|key| (*key).to_owned()).collect();
        plans.push(base.regress_out(&keys, Some("counts"), "r").unwrap());
    }
    // Cross-cell steps.
    for flavor in [
        HvgFlavor::Seurat,
        HvgFlavor::CellRanger,
        HvgFlavor::SeuratV3,
    ] {
        for n_top_genes in [None, Some(2), Some(u64::MAX)] {
            for batch_key in [None, Some("batch")] {
                plans.push(
                    base.highly_variable_genes(None, flavor, n_top_genes, batch_key)
                        .unwrap(),
                );
            }
        }
    }
    plans.push(
        base.highly_variable_genes(Some("counts"), HvgFlavor::SeuratV3, Some(2), Some("batch"))
            .unwrap(),
    );
    plans.push(base.pca(None, "X_new", 2, u64::MAX, None).unwrap());
    plans.push(base.pca(Some("counts"), "X_pca", 3, 0, None).unwrap());
    plans.push(base.pca(None, "X_new", None, 0, None).unwrap());
    for predicate in feature_predicates() {
        if predicate.is_metadata_only() {
            plans.push(base.pca(None, "X_new", 2, 1, Some(&predicate)).unwrap());
        }
    }
    // Columns.
    plans.push(
        base.with_cells([
            (
                "ratio".to_owned(),
                bin(cell("total"), BinaryOp::Div, cell("score")),
            ),
            (
                "big".to_owned(),
                bin(cell("score"), BinaryOp::Gt, Literal::Int(2)),
            ),
            (
                "constant".to_owned(),
                bin(Literal::Int(1), BinaryOp::Add, Literal::Int(2)),
            ),
            (
                "score".to_owned(),
                bin(cell("score"), BinaryOp::Mul, Literal::Float(f64::NAN)),
            ),
            ("Ünï".to_owned(), CellExpr::feature_values(None, "G1")),
        ])
        .unwrap(),
    );
    plans.push(
        base.with_features([
            (
                "dispersion".to_owned(),
                bin(feature("mean"), BinaryOp::Mul, Literal::Int(2)),
            ),
            (
                "in_cell".to_owned(),
                FeatureExpr::cell_values(None, "AAAC-1"),
            ),
        ])
        .unwrap(),
    );
    plans.push(base.with_cells(Vec::<(String, CellExpr)>::new()).unwrap());
    // Graphs and clusters.
    let pca = base.pca(None, "X_new", 3, 0, None).unwrap();
    for metric in [Metric::Euclidean, Metric::Cosine] {
        for search in [NeighborSearch::Exact, NeighborSearch::Approximate] {
            plans.push(
                pca.neighbors(Neighbors {
                    embedding: "X_new".to_owned(),
                    n_components: Some(2),
                    metric,
                    search,
                    seed: 7,
                    ..neighbors(Some("new"))
                })
                .unwrap(),
            );
        }
    }
    let graphs = base.neighbors(neighbors(None)).unwrap();
    plans.push(Arc::clone(&graphs));
    for method in [ClusterMethod::Leiden, ClusterMethod::Louvain] {
        plans.push(
            graphs
                .cluster(cluster(method, "connectivities", method.name()))
                .unwrap(),
        );
        plans.push(
            graphs
                .cluster(Cluster {
                    resolution: 0.1 + 0.7,
                    seed: u64::MAX,
                    ..cluster(method, "connectivities", "cluster")
                })
                .unwrap(),
        );
        // A restricted clustering (issue #84), on labels the plan computes.
        let labelled = graphs
            .cluster(cluster(method, "connectivities", "first"))
            .unwrap();
        plans.push(
            labelled
                .cluster(Cluster {
                    restrict_to: Some(RestrictTo {
                        column: "first".to_owned(),
                        groups: vec!["3".to_owned(), "1".to_owned()],
                    }),
                    ..cluster(method, "connectivities", "second")
                })
                .unwrap(),
        );
    }
    plans.push(graphs.umap(Umap::default()).unwrap());
    plans.push(base.tsne(Tsne::new("X_pca")).unwrap());
    let tsne = Tsne {
        n_components: 3,
        perplexity: 0.1 + 1.2,
        metric: Metric::Cosine,
        search: NeighborSearch::Approximate,
        early_exaggeration: 4.0,
        learning_rate: Some(200.5),
        n_epochs: 251,
        init: TsneInit::Random,
        seed: u64::MAX,
        into: "X_new".to_owned(),
        ..Tsne::new("X_pca")
    };
    plans.push(base.tsne(tsne).unwrap());
    // Weighted nearest neighbours (issue #62), of a second embedding given by value.
    let second = WithEmbedding::new("second", 2, GivenValues::Float32(vec![0.1; 2 * 4]));
    let pair = base.with_embedding(second).unwrap();
    let weighted = WeightedNeighbors::new(("rna", "X_pca"), ("Ünï", "second"));
    plans.push(pair.weighted_neighbors(weighted.clone()).unwrap());
    let weighted = WeightedNeighbors {
        n_neighbors: 7,
        n_candidates: 8,
        key: Some("wnn".to_owned()),
        ..weighted
    };
    plans.push(pair.weighted_neighbors(weighted).unwrap());
    let map = graphs.diffmap(Diffmap::default()).unwrap();
    plans.push(map.dpt(Dpt::new("cell-1")).unwrap());
    plans.push(map);
    // A cell embedding given by value (task 6.11), in both dtypes, after a cell filter.
    let given = |width: u64, values| WithEmbedding::new("X_scVI", width, values);
    plans.push(
        base.with_embedding(given(2, GivenValues::Float32(vec![0.1; 2 * 4])))
            .unwrap(),
    );
    plans.push(
        base.filter_cells(&cell_predicates()[0])
            .unwrap()
            .with_embedding(given(
                1,
                GivenValues::Float64(vec![-0.0, 1e-300, 0.1 + 0.2]),
            ))
            .unwrap(),
    );
    plans.push(
        graphs
            .umap(Umap {
                n_components: 3,
                min_dist: 0.1 + 0.2,
                spread: 1.5,
                n_epochs: Some(200),
                alpha: 0.25,
                gamma: 0.0,
                negative_sample_rate: 0,
                init: UmapInit::Random,
                seed: u64::MAX,
                into: "X_new".to_owned(),
                ..Umap::default()
            })
            .unwrap(),
    );
    // Doublets.
    plans.push(base.scrublet(Some("counts"), Scrublet::default()).unwrap());
    plans.push(
        base.scrublet(
            None,
            Scrublet {
                batch_key: Some("batch".to_owned()),
                sim_doublet_ratio: 0.1 + 0.2,
                expected_doublet_rate: 0.06,
                stdev_doublet_rate: 0.0,
                n_prin_comps: 2,
                n_neighbors: Some(5),
                threshold: Some(-0.25),
                seed: u64::MAX,
                score_into: "Ünï score".to_owned(),
                predicted_into: "doublet".to_owned(),
            },
        )
        .unwrap(),
    );
    // Gene set scores.
    let ids = |ids: &[&str]| ids.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>();
    plans.push(
        base.score_genes(None, ScoreGenes::new(ids(&["G2"])))
            .unwrap(),
    );
    plans.push(
        base.score_genes(
            Some("counts"),
            ScoreGenes {
                gene_list: ids(&["G3", "G1"]).into(),
                gene_pool: Some(ids(&["G1", "G3"]).into()),
                ctrl_as_ref: false,
                ctrl_size: 1,
                n_bins: 2,
                seed: u64::from(u32::MAX),
                into: "Ünï score".to_owned(),
                cell_cycle: None,
            },
        )
        .unwrap(),
    );
    plans.push(
        base.score_genes(
            None,
            ScoreGenes {
                cell_cycle: Some(CellCycle {
                    g2m_genes: ids(&["G3", "G1"]).into(),
                    g2m_into: "Ünï score".to_owned(),
                    phase_into: "phase".to_owned(),
                }),
                ..ScoreGenes::new(ids(&["G2"]))
            },
        )
        .unwrap(),
    );
    for method in [
        GeneSetMethod::Ulm,
        GeneSetMethod::Aucell {
            n_up: None,
            seed: u64::MAX,
        },
        GeneSetMethod::Aucell {
            n_up: Some(2),
            seed: 0,
        },
    ] {
        let sets = vec![
            GeneSet {
                name: "Ünï set".to_owned(),
                targets: ids(&["G3", "G1"]),
                weights: Some(vec![0.1 + 0.2, -1e-300]),
            },
            GeneSet {
                name: "b".to_owned(),
                targets: ids(&["G2"]),
                weights: None,
            },
        ];
        plans.push(
            base.score_gene_sets(
                None,
                ScoreGeneSets {
                    sets: sets.into(),
                    method,
                    min_targets: 1,
                    into: "tf".to_owned(),
                },
            )
            .unwrap(),
        );
    }
    // Cell types.
    let types = AnnotateCellTypes::new(Arc::new(CellTypeModel {
        name: "Ünï.pkl".to_owned(),
        cell_types: vec!["a/b".to_owned(), "c d".to_owned()],
        n_features: 9,
        features: vec!["G3".to_owned(), "G1".to_owned()],
        same_symbol: std::collections::BTreeMap::from([("G1".to_owned(), vec!["G2".to_owned()])]),
        means: vec![0.1 + 0.2, 0.0],
        scales: vec![1e-300, 2.0],
        coefficients: vec![-1.5, f64::from(0.1_f32)],
        intercepts: vec![-0.5],
    }));
    plans.push(base.annotate_cell_types(None, types.clone()).unwrap());
    let types = AnnotateCellTypes {
        clusters: Some("batch".to_owned()),
        min_proportion: 0.1 + 0.2,
        min_probability: Some(0.5),
        scores: Some(CellTypeScores::Decision),
        prefix: "ct_".to_owned(),
        ..types
    };
    plans.push(base.annotate_cell_types(Some("counts"), types).unwrap());
    // Labels of a reference, plain and scaled.
    for scaling in [
        None,
        Some(ReferenceScaling {
            zero_center: true,
            max_value: Some(0.1 + 0.2),
        }),
    ] {
        let reference = LabelReference::new(
            "Ünï/ref.cpx".to_owned(),
            40,
            5,
            ("kind".to_owned(), vec!["b".to_owned(), "a".to_owned()]),
            ("X_ref".to_owned(), "X_ref_loadings".to_owned(), 2),
            ("log1p".to_owned(), scaling),
            vec!["G1".to_owned(), "G3".to_owned()],
            9,
        );
        let params = TransferLabels::new(Arc::new(reference));
        plans.push(base.transfer_labels(None, params.clone()).unwrap());
        let params = TransferLabels {
            n_neighbors: 40,
            n_components: Some(1),
            metric: Metric::Cosine,
            min_overlap: 0.1 + 0.2,
            into: "Ünï".to_owned(),
            embedding_into: "X_new".to_owned(),
            ..params
        };
        plans.push(base.transfer_labels(Some("counts"), params).unwrap());
    }
    // Ambient RNA removal, estimated and given.
    for contamination in [None, Some(0.1 + 0.2)] {
        plans.push(
            base.remove_ambient(
                Some("counts"),
                "corrected",
                AmbientRna {
                    feature_ids: base.features().to_vec().into(),
                    ambient_counts: (0..base.features().len())
                        .map(|count| count as f64 / 3.0)
                        .collect(),
                    clusters: "cell_id".to_owned(),
                    contamination,
                    contamination_into: "Ünï rho".to_owned(),
                },
            )
            .unwrap(),
        );
    }
    // RNA velocity, with scVelo's names and others.
    {
        let mut plan = Arc::clone(&base);
        for name in ["spliced", "unspliced"] {
            plan = plan
                .normalize_total(Some(1e4), Some("counts"), name)
                .unwrap();
        }
        let graph = plan.neighbors(neighbors(None)).unwrap();
        let moments = graph.velocity_moments(VelocityMoments::default()).unwrap();
        plans.push(moments.velocity(Velocity::default()).unwrap());
        let features = FeatureExpr::column("feature_id")
            .null_test(NullTest::IsNotNull)
            .unwrap();
        plans.push(
            moments
                .velocity(Velocity {
                    into: "Other.v-1".to_owned(),
                    percentile: 0.1 + 0.2,
                    min_r2: -1.5,
                    min_ratio: 0.0,
                    features: Some(features),
                    ..Velocity::default()
                })
                .unwrap(),
        );
        plans.push(moments);
    }
    // Sinks end plans.
    for sink in [
        Sink::Zarr {
            path: "s3://out/pbmc.cpx".to_owned(),
        },
        Sink::H5ad {
            path: "out/pbmc.h5ad".to_owned(),
        },
    ] {
        plans.push(scan().sink(sink.clone()).unwrap());
        plans.push(graphs.sink(sink).unwrap());
    }
    // A whole pipeline, and a long chain.
    let pipeline = scan()
        .filter_cells(&bin(cell("score"), BinaryOp::GtEq, Literal::Int(1)))
        .unwrap()
        .filter_features(&bin(
            feature("n_cells").recompute().unwrap(),
            BinaryOp::GtEq,
            Literal::Int(1),
        ))
        .unwrap()
        .normalize_total(Some(1e4), Some("counts"), "normalized")
        .unwrap()
        .log1p(Some("normalized"), "log1p")
        .unwrap()
        .with_default_layer("log1p")
        .unwrap()
        .highly_variable_genes(None, HvgFlavor::Seurat, None, None)
        .unwrap()
        .filter_features(&feature("highly_variable"))
        .unwrap()
        .scale(None, "scaled", true, Some(10.0))
        .unwrap()
        .pca(Some("scaled"), "X_pca", 2, 0, None)
        .unwrap()
        .neighbors(neighbors(None))
        .unwrap()
        .cluster(cluster(ClusterMethod::Leiden, "connectivities", "leiden"))
        .unwrap()
        .sink(Sink::Zarr {
            path: "out.cpx".to_owned(),
        })
        .unwrap();
    plans.push(pipeline);
    let mut long = scan();
    for _ in 0..2_000 {
        long = long.filter_features(&feature("highly_variable")).unwrap();
    }
    plans.push(long);
    plans
}

/// The round trip of `plan` is exact; returns its text.
fn assert_round_trip(plan: &Arc<Plan>) -> String {
    let json = plan.to_json();
    let back = Plan::from_json(&json).unwrap_or_else(|error| panic!("{error}\n{plan}"));
    // Task 8.4: the text matches the published JSON Schema and has no diagnostics.
    let diagnostics = cytoplex_plan::validate_plan_json(&json);
    assert!(diagnostics.is_empty(), "{diagnostics:?}\n{plan}");
    assert_eq!(back.to_json(), json, "{plan}");
    // A NaN literal is never equal to itself; the text above is the check then.
    if !json.contains("\"NaN\"") {
        assert_eq!(*back, **plan);
    }
    for (left, right) in back.nodes().zip(plan.nodes()) {
        assert_eq!(left.id(), right.id());
        assert_eq!(left.name(), right.name());
        assert_eq!(left.output_schema(), right.output_schema());
        assert_eq!(left.features(), right.features());
        assert_eq!(left.default_layer(), right.default_layer());
        assert_eq!(left.removed_features(), right.removed_features());
    }
    assert_eq!(back.nodes().count(), plan.nodes().count());
    json
}

#[test]
fn every_plan_of_the_corpus_round_trips_exactly() {
    let plans = corpus();
    assert!(plans.len() > 100, "{}", plans.len());
    for plan in &plans {
        assert_round_trip(plan);
    }
}

#[test]
fn equal_plans_write_equal_text() {
    let left = corpus();
    let right = corpus();
    for (left, right) in left.iter().zip(&right) {
        assert_eq!(left.to_json(), right.to_json());
    }
}

#[test]
fn the_text_has_a_version_stable_ids_and_the_methods() {
    let plan = layered()
        .filter_cells(&bin(cell("score"), BinaryOp::Gt, Literal::Int(1)))
        .unwrap()
        .cluster(cluster(ClusterMethod::Louvain, "connectivities", "louvain"))
        .unwrap()
        .sink(Sink::H5ad {
            path: "out.h5ad".to_owned(),
        })
        .unwrap();
    let json: Value = serde_json::from_str(&plan.to_json()).unwrap();
    assert_eq!(json["format"], "cytoplex-plan");
    assert_eq!(json["version"], PLAN_JSON_VERSION);
    assert_eq!(PLAN_JSON_VERSION, 2);
    let nodes = json["nodes"].as_array().unwrap();
    let mut chain: Vec<&Plan> = plan.nodes().collect();
    chain.reverse();
    assert_eq!(nodes.len(), chain.len());
    for (position, (node, built)) in nodes.iter().zip(chain).enumerate() {
        assert_eq!(node["id"], position);
        assert_eq!(node["id"], built.id().0);
        let input = if position == 0 {
            Value::Null
        } else {
            Value::from(position - 1)
        };
        assert_eq!(node["input"], input);
        assert_eq!(node["step"]["method"], built.node().method());
    }
    // The predicate is resolved (R6) and flat, the root last.
    assert_eq!(
        nodes[2]["step"]["predicate"],
        serde_json::json!([
            {"op": "column", "name": "score"},
            {"op": "int", "value": 1},
            {"op": "binary", "operator": ">", "left": 0, "right": 1}
        ])
    );
    // The scan carries its snapshot: schema, feature IDs and symbols.
    let step = &nodes[0]["step"];
    assert_eq!(step["feature_ids"], serde_json::json!(["G1", "G2", "G3"]));
    assert_eq!(step["symbols"], serde_json::json!(["TBCE", "TBCE", "CD3E"]));
    assert_eq!(step["schema"]["n_features"], 3);
}

#[test]
fn every_method_name_of_the_corpus_is_the_nodes_method() {
    for plan in corpus() {
        let json: Value = serde_json::from_str(&plan.to_json()).unwrap();
        let mut chain: Vec<&Plan> = plan.nodes().collect();
        chain.reverse();
        for (node, built) in json["nodes"].as_array().unwrap().iter().zip(chain) {
            assert_eq!(node["step"]["method"], built.node().method());
        }
    }
}

#[test]
fn reading_needs_no_store_and_names_stay_resolved() {
    // The predicate names a feature by symbol and the default layer; the text holds the
    // feature ID and the layer in full, and so does the plan read back.
    let plan = layered()
        .filter_cells(&bin(
            CellExpr::col_by_symbol(None, "CD3E").unwrap(),
            BinaryOp::Gt,
            Literal::Int(0),
        ))
        .unwrap();
    let json = assert_round_trip(&plan);
    assert!(
        json.contains(r#"{"op":"feature_values","layer":"log1p","feature_id":"G3"}"#),
        "{json}"
    );
}

// --- Refusals ------------------------------------------------------------------

fn edited(plan: &Arc<Plan>, edit: impl FnOnce(&mut Value)) -> String {
    let mut json: Value = serde_json::from_str(&plan.to_json()).unwrap();
    edit(&mut json);
    json.to_string()
}

fn refused(text: &str) -> CytoplexError {
    let error = Plan::from_json(text).unwrap_err();
    // Task 8.4: `validate_plan_json` reports it too, first, with the same code.
    let diagnostics = cytoplex_plan::validate_plan_json(text);
    assert_eq!(
        diagnostics.first().map(cytoplex_plan::PlanDiagnostic::code),
        Some(error.code()),
        "{error}\n{diagnostics:?}"
    );
    error
}

#[test]
fn another_version_is_ky_e218_before_anything_else() {
    let plan = layered();
    let text = edited(&plan, |json| {
        json["version"] = Value::from(1);
        json["nodes"] = Value::from("whatever version 1 holds");
    });
    let error = refused(&text);
    assert_eq!(error.code(), "CP-E218");
    assert!(error.to_string().contains("version 1"), "{error}");
    assert!(error.to_string().contains("only version 2"), "{error}");
}

#[test]
fn broken_text_is_ky_e217_with_where_and_what() {
    let plan = layered()
        .filter_cells(&bin(cell("score"), BinaryOp::Gt, Literal::Int(1)))
        .unwrap();
    let cases: Vec<(String, &str)> = vec![
        ("not json".to_owned(), "line 1 column"),
        ("{}".to_owned(), "key 'version': it is missing"),
        (
            r#"{"format":"other","version":2,"nodes":[]}"#.to_owned(),
            r#"it is "other""#,
        ),
        (
            r#"{"format":"cytoplex-plan","version":2,"nodes":[]}"#.to_owned(),
            "at least one node",
        ),
        (
            edited(&plan, |json| json["extra"] = Value::from(1)),
            "unknown field `extra`",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][1]["step"]["method"] = Value::from("explode")
            }),
            "unknown variant `explode`",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][1]["step"]["colour"] = Value::from("red")
            }),
            "unknown field `colour`",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][1]["step"]
                    .as_object_mut()
                    .unwrap()
                    .remove("layer");
            }),
            "missing field `layer`",
        ),
        (
            edited(&plan, |json| json["nodes"][1]["id"] = Value::from(5)),
            "node 1 (with_default_layer)",
        ),
        (
            edited(&plan, |json| json["nodes"][2]["input"] = Value::from(0)),
            "chains only",
        ),
        (
            edited(&plan, |json| json["nodes"][0]["input"] = Value::from(0)),
            "node 0 (scan)",
        ),
        (
            edited(&plan, |json| {
                let nodes = json["nodes"].as_array_mut().unwrap();
                nodes.swap(0, 1);
                nodes[0]["id"] = Value::from(0);
                nodes[0]["input"] = Value::Null;
                nodes[1]["id"] = Value::from(1);
                nodes[1]["input"] = Value::from(0);
            }),
            "the first node of a plan is a scan",
        ),
        (
            edited(&plan, |json| {
                let scan = json["nodes"][0].clone();
                json["nodes"][1]["step"] = scan["step"].clone();
            }),
            "only the first node is a scan",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][0]["step"]["feature_ids"] = serde_json::json!(["G1", "G2"]);
            }),
            "2 feature IDs",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][0]["step"]["feature_ids"] = serde_json::json!(["G1", "G1", "G2"]);
            }),
            "not unique",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][0]["step"]["symbols"] = serde_json::json!(["A"]);
            }),
            "1 symbols for 3 features",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][2]["step"]["predicate"][2]["left"] = Value::from(2);
            }),
            "node 2 (filter_cells), predicate entry 2",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][2]["step"]["predicate"] = serde_json::json!([]);
            }),
            "no entries",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][2]["step"]["predicate"][0] =
                    serde_json::json!({"op": "cell_values", "layer": "counts", "cell_id": "c"});
            }),
            "'cell_values' makes a feature expression",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][2]["step"]["predicate"][1] =
                    serde_json::json!({"op": "float", "value": "NotANumber"});
            }),
            "line 1 column",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][2]["step"]["predicate"][2]["operator"] = Value::from("**");
            }),
            "unknown variant `**`",
        ),
    ];
    for (text, expected) in cases {
        let error = refused(&text);
        assert_eq!(error.code(), "CP-E217", "{expected}: {error}");
        assert!(error.to_string().contains(expected), "{expected}: {error}");
    }
}

#[test]
fn the_version_is_checked_first_and_must_be_an_integer() {
    for (text, code, expected) in [
        (
            r#"{"version":3,"format":"something else","nodes":7}"#,
            "CP-E218",
            "version 3",
        ),
        (
            r#"{"format":"cytoplex-plan","version":-1,"nodes":[]}"#,
            "CP-E217",
            "non-negative integer",
        ),
        (
            r#"{"format":"cytoplex-plan","version":"2","nodes":[]}"#,
            "CP-E217",
            "non-negative integer",
        ),
        (
            r#"{"format":"cytoplex-plan","version":1.0,"nodes":[]}"#,
            "CP-E217",
            "non-negative integer",
        ),
        (
            r#"{"format":"cytoplex-plan","nodes":[]}"#,
            "CP-E217",
            "key 'version'",
        ),
        (r#"{"version":2,"nodes":[]}"#, "CP-E217", "key 'format'"),
    ] {
        let error = refused(text);
        assert_eq!(error.code(), code, "{text}: {error}");
        assert!(error.to_string().contains(expected), "{text}: {error}");
    }
}

#[test]
fn a_scan_schema_no_store_has_is_refused() {
    let plan = layered();
    let cases: Vec<(String, &str)> = vec![
        (
            edited(&plan, |json| {
                json["nodes"][0]["step"]["schema"]["tiling"]["cell_block_size"] = Value::from(0);
            }),
            "cell_block_size = 0",
        ),
        (
            edited(&plan, |json| {
                let layers = json["nodes"][0]["step"]["schema"]["layers"]
                    .as_array_mut()
                    .unwrap();
                let first = layers[0].clone();
                layers.push(first);
            }),
            "the layer 'counts' twice",
        ),
        (
            edited(&plan, |json| {
                let columns = json["nodes"][0]["step"]["schema"]["cells"]["columns"]
                    .as_array_mut()
                    .unwrap();
                let first = columns[1].clone();
                columns.push(first);
            }),
            "the cell column 'n_features' twice",
        ),
        (
            edited(&plan, |json| {
                let schema = &mut json["nodes"][0]["step"]["schema"];
                schema["cells"]["columns"][1]["from_cells"] = true.into();
            }),
            "its cell column 'n_features' has from_cells",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][0]["step"]["schema"]["modalities"] =
                    serde_json::json!([{"name": "adt", "same_cells": true}]);
            }),
            "it lists modalities, so it cannot have features or layers itself",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][0]["step"]["schema"]["default_layer"] = "gone".into();
            }),
            "its schema's default_layer 'gone' is none of its layers",
        ),
    ];
    for (text, expected) in cases {
        let error = refused(&text);
        assert_eq!(error.code(), "CP-E217", "{expected}: {error}");
        assert!(error.to_string().contains(expected), "{expected}: {error}");
    }
}

#[test]
fn shared_entries_cannot_expand_without_bound() {
    // 30 entries, each `previous & previous`: 2^30 nodes once expanded.
    let plan = scan().filter_cells(&cell("flag")).unwrap();
    let text = edited(&plan, |json| {
        let mut entries = vec![serde_json::json!({"op": "column", "name": "flag"})];
        for position in 0..30 {
            entries.push(serde_json::json!(
                {"op": "binary", "operator": "&", "left": position, "right": position}
            ));
        }
        json["nodes"][1]["step"]["predicate"] = Value::from(entries);
    });
    let started = std::time::Instant::now();
    let error = refused(&text);
    assert!(started.elapsed().as_secs() < 5);
    assert_eq!(error.code(), "CP-E217");
    assert!(error.to_string().contains("predicate entry 19"), "{error}");
    assert!(error.to_string().contains("1000000"), "{error}");
}

#[test]
fn text_edited_into_an_invalid_plan_is_refused_by_the_builders() {
    let plan = layered()
        .filter_cells(&bin(cell("score"), BinaryOp::Gt, Literal::Int(1)))
        .unwrap()
        .pca(None, "X_new", 2, 0, None)
        .unwrap();
    let cases: Vec<(String, &str)> = vec![
        (
            edited(&plan, |json| {
                json["nodes"][1]["step"]["layer"] = Value::from("raw")
            }),
            "CP-E109",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][2]["step"]["predicate"][0]["name"] = Value::from("scores");
            }),
            "CP-E210",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][2]["step"]["predicate"][1] =
                    serde_json::json!({"op": "string", "value": "x"});
            }),
            "CP-E205",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][3]["step"]["n_components"] = Value::from(0)
            }),
            "CP-E215",
        ),
        (
            edited(&plan, |json| {
                json["nodes"][2]["step"]["predicate"][0] =
                    serde_json::json!({"op": "col", "name": "log1p:", "layer": null, "by": null});
            }),
            "CP-E208",
        ),
        (
            edited(&plan, |json| {
                let sink = serde_json::json!({"id": 1, "input": 0, "step": {"method": "sink_zarr", "path": "a"}});
                let nodes = json["nodes"].as_array_mut().unwrap();
                nodes.insert(1, sink);
                for (position, node) in nodes.iter_mut().enumerate().skip(1) {
                    node["id"] = Value::from(position);
                    node["input"] = Value::from(position - 1);
                }
            }),
            "CP-E216",
        ),
    ];
    for (text, code) in cases {
        let error = refused(&text);
        assert_eq!(error.code(), code, "{error}");
    }
}

// --- Random chains --------------------------------------------------------------

/// A random cell expression over the corpus schema's names (may be ill-typed: the
/// builders then refuse the step, and the chain goes on without it).
fn cell_expr() -> impl Strategy<Value = CellExpr> {
    let leaf = prop_oneof![
        prop::sample::select(vec!["score", "flag", "batch", "stage", "total", "cell_id"])
            .prop_map(cell),
        prop::sample::select(vec!["G1", "G2", "G3"])
            .prop_map(|feature_id| CellExpr::feature_values(None, feature_id)),
        (0..4_u64).prop_map(|component| CellExpr::embedding("X_pca", component)),
    ];
    leaf.prop_recursive(4, 24, 2, |inner| {
        prop_oneof![
            (inner.clone(), operator(), inner.clone())
                .prop_filter_map("kinds", |(left, op, right)| Expr::binary(left, op, right)
                    .ok()),
            (inner.clone(), operator(), literal())
                .prop_filter_map("kinds", |(left, op, right)| Expr::binary(left, op, right)
                    .ok()),
            inner
                .clone()
                .prop_filter_map("kinds", |expr| expr.not().ok()),
            inner.clone().prop_filter_map("kinds", |expr| expr
                .str(StrFunction::StartsWith("A".to_owned()))
                .ok()),
            inner.prop_filter_map("kinds", |expr| expr.null_test(NullTest::IsNull).ok()),
        ]
    })
}

fn operator() -> impl Strategy<Value = BinaryOp> {
    prop::sample::select(vec![
        BinaryOp::Eq,
        BinaryOp::NotEq,
        BinaryOp::Lt,
        BinaryOp::LtEq,
        BinaryOp::Gt,
        BinaryOp::GtEq,
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::And,
        BinaryOp::Or,
    ])
}

fn literal() -> impl Strategy<Value = Literal> {
    prop_oneof![
        any::<bool>().prop_map(Literal::Boolean),
        any::<i64>().prop_map(Literal::Int),
        any::<f64>().prop_map(Literal::Float),
        "\\PC{0,6}".prop_map(Literal::String),
    ]
}

/// One step of a random chain.
#[derive(Debug, Clone)]
enum Step {
    DefaultLayer(&'static str),
    FilterCells(CellExpr),
    FilterFeatures(&'static str),
    SelectFeatures(Vec<String>),
    TakeCells(Vec<String>),
    Sample(SampleSize, bool),
    Downsample(CountTarget, &'static str, &'static str),
    Clr(ClrPer, &'static str, &'static str),
    Dsb(bool, bool, &'static str, &'static str),
    NormalizeTotal(Option<f64>, String),
    Log1p(String),
    Scale(bool, Option<f64>, String),
    Pearson(f64, Option<f64>, String),
    RegressOut(Vec<String>, String),
    Hvg(HvgFlavor, Option<u64>, bool),
    Pca(u64, u64, String),
    WithCells(String, CellExpr),
    Neighbors(Option<u64>, u64, Option<String>),
    Cluster(ClusterMethod, f64, String),
    Sink(bool, String),
}

fn name() -> impl Strategy<Value = String> {
    // Mostly valid names; a few that some builders refuse.
    prop::sample::select(vec![
        "a",
        "b",
        "c",
        "log1p",
        "X_new",
        "out",
        "Ünï code",
        "a b",
        "a:b",
        "",
    ])
    .prop_map(str::to_owned)
}

/// Mostly positive finite floats, sometimes anything (refused where not accepted).
fn positive() -> impl Strategy<Value = f64> {
    prop_oneof![4 => 1e-6..1e6_f64, 1 => any::<f64>()]
}

fn step() -> impl Strategy<Value = Step> {
    let ids = |pool: Vec<&'static str>| {
        prop::sample::subsequence(pool.clone(), 0..=pool.len())
            .prop_shuffle()
            .prop_map(|ids| ids.into_iter().map(str::to_owned).collect::<Vec<_>>())
    };
    prop_oneof![
        3 => prop::sample::select(vec!["counts", "log1p", "a", "missing"]).prop_map(Step::DefaultLayer),
        3 => cell_expr().prop_map(Step::FilterCells),
        2 => prop::sample::select(vec!["highly_variable", "mean", "n_cells"]).prop_map(Step::FilterFeatures),
        1 => ids(vec!["G1", "G2", "G3"]).prop_map(Step::SelectFeatures),
        1 => ids(vec!["c1", "c2", "c3", "c4", "c5"]).prop_map(Step::TakeCells),
        1 => (prop_oneof![(0..9_u64).prop_map(SampleSize::Count), (0.0..1.2_f64).prop_map(SampleSize::Fraction)], any::<bool>())
            .prop_map(|(size, by)| Step::Sample(size, by)),
        1 => (
            prop_oneof![(0..40_u64).prop_map(CountTarget::PerCell), (0..200_u64).prop_map(CountTarget::Total)],
            prop::sample::select(vec!["counts", "log1p", "a"]),
            prop::sample::select(vec!["a", "b", "counts"])
        )
            .prop_map(|(target, layer, into)| Step::Downsample(target, layer, into)),
        1 => (
            prop::sample::select(vec![ClrPer::Cell, ClrPer::Feature]),
            prop::sample::select(vec!["a", "b", "counts"]),
            prop::sample::select(vec!["a", "b", "counts"])
        )
            .prop_map(|(per, layer, into)| Step::Clr(per, layer, into)),
        1 => (
            any::<bool>(),
            any::<bool>(),
            prop::sample::select(vec!["a", "b", "counts"]),
            prop::sample::select(vec!["a", "b", "counts"])
        )
            .prop_map(|(denoise, control, layer, into)| Step::Dsb(denoise, control, layer, into)),
        2 => (proptest::option::of(positive()), name()).prop_map(|(sum, into)| Step::NormalizeTotal(sum, into)),
        2 => name().prop_map(Step::Log1p),
        2 => (any::<bool>(), proptest::option::of(positive()), name())
            .prop_map(|(center, max, into)| Step::Scale(center, max, into)),
        1 => (positive(), proptest::option::of(positive()), name())
            .prop_map(|(theta, clip, into)| Step::Pearson(theta, clip, into)),
        1 => (ids(vec!["total", "score", "flag", "batch", "missing"]), name())
            .prop_map(|(keys, into)| Step::RegressOut(keys, into)),
        2 => (
            prop::sample::select(vec![HvgFlavor::Seurat, HvgFlavor::CellRanger, HvgFlavor::SeuratV3, HvgFlavor::PearsonResiduals]),
            proptest::option::of(0..5_u64),
            any::<bool>()
        )
            .prop_map(|(flavor, n, batch)| Step::Hvg(flavor, n, batch)),
        2 => (0..4_u64, any::<u64>(), name()).prop_map(|(n, seed, into)| Step::Pca(n, seed, into)),
        2 => (name(), cell_expr()).prop_map(|(name, expr)| Step::WithCells(name, expr)),
        2 => (proptest::option::of(0..4_u64), 0..20_u64, proptest::option::of(name()))
            .prop_map(|(n, k, key)| Step::Neighbors(n, k, key)),
        2 => (
            prop::sample::select(vec![ClusterMethod::Leiden, ClusterMethod::Louvain]),
            positive(),
            name()
        )
            .prop_map(|(method, resolution, into)| Step::Cluster(method, resolution, into)),
        // Rare: a sink ends the chain.
        1 => (any::<bool>(), name()).prop_map(|(zarr, path)| Step::Sink(zarr, path)),
    ]
}

/// A background of every feature the plan may have, with an isotype control if asked.
fn dsb(plan: &Plan, denoise: bool, control: bool) -> Dsb {
    let feature_ids: Arc<[String]> = plan.features().into();
    let n = feature_ids.len();
    Dsb {
        means: (0..n).map(|feature| 2.5 + feature as f64 / 8.0).collect(),
        stds: (0..n).map(|feature| 0.25 + feature as f64 / 16.0).collect(),
        denoise,
        isotype_controls: feature_ids
            .iter()
            .take(usize::from(control))
            .cloned()
            .collect(),
        feature_ids,
    }
}

fn apply(plan: &Arc<Plan>, step: Step) -> Result<Arc<Plan>, CytoplexError> {
    match step {
        Step::DefaultLayer(layer) => plan.with_default_layer(layer),
        Step::FilterCells(predicate) => plan.filter_cells(&predicate),
        Step::FilterFeatures(column) => plan.filter_features(&feature(column)),
        Step::SelectFeatures(ids) => plan.select_features(ids),
        Step::TakeCells(ids) => plan.take_cells(ids),
        Step::Sample(size, by) => plan.sample(size, by.then_some("batch"), 3),
        Step::Downsample(target, layer, into) => {
            plan.downsample_counts(Some(layer), into, target, 5)
        }
        Step::Clr(per, layer, into) => plan.normalize_clr(Some(layer), into, per),
        Step::Dsb(denoise, control, layer, into) => {
            plan.normalize_dsb(Some(layer), into, dsb(plan, denoise, control))
        }
        Step::NormalizeTotal(sum, into) => plan.normalize_total(sum, None, &into),
        Step::Log1p(into) => plan.log1p(None, &into),
        Step::Pearson(theta, clip, into) => {
            plan.normalize_pearson_residuals(None, &into, theta, clip)
        }
        Step::RegressOut(keys, into) => plan.regress_out(&keys, None, &into),
        Step::Scale(center, max, into) => plan.scale(None, &into, center, max),
        Step::Hvg(flavor, n, batch) => {
            plan.highly_variable_genes(None, flavor, n, batch.then_some("batch"))
        }
        Step::Pca(n, seed, into) => plan.pca(None, &into, n, seed, None),
        Step::WithCells(name, expr) => plan.with_cells([(name, expr)]),
        Step::Neighbors(n_components, n_neighbors, key) => plan.neighbors(Neighbors {
            n_components,
            n_neighbors,
            key,
            ..neighbors(None)
        }),
        Step::Cluster(method, resolution, into) => plan.cluster(Cluster {
            resolution,
            ..cluster(method, "connectivities", &into)
        }),
        Step::Sink(zarr, path) => plan.sink(if zarr {
            Sink::Zarr { path }
        } else {
            Sink::H5ad { path }
        }),
    }
}

proptest! {
    #![proptest_config(crate::property_cases::config(256))]

    #[test]
    fn random_chains_round_trip_exactly(start in 0..4_usize, steps in proptest::collection::vec(step(), 0..16)) {
        let mut plan = match start {
            3 => layered(),
            start => Arc::clone(&scans()[start]),
        };
        for step in steps {
            if let Ok(next) = apply(&plan, step) {
                plan = next;
            }
        }
        assert_round_trip(&plan);
    }

    #[test]
    fn random_float_literals_keep_their_bits(value in any::<f64>()) {
        let plan = scan()
            .filter_cells(&bin(cell("total"), BinaryOp::Gt, Literal::Float(value)))
            .unwrap();
        let back = Plan::from_json(&plan.to_json()).unwrap();
        let cytoplex_plan::Plan::Filter(node) = &*back else { panic!("not a filter") };
        let cytoplex_plan::Predicate::Cells(predicate) = node.params().predicate() else { panic!("not cells") };
        let cytoplex_core::ExprNode::Binary { right, .. } = predicate.node().as_ref() else { panic!("not binary") };
        let cytoplex_core::ExprNode::Literal(Literal::Float(read)) = right.as_ref() else { panic!("not a float") };
        prop_assert_eq!(read.to_bits(), value.to_bits());
    }
}

#[test]
fn pca_features_replay_as_resolved() {
    // Issue #73: `features="auto"` is resolved when the step is built, so the text holds
    // the features as if typed, and replaying it never resolves again: every feature stays
    // every feature though the store has `highly_variable`, and the column stays the set.
    let auto = layered().pca_auto_features();
    assert!(auto.is_some());
    let subset = layered().pca(None, "X_new", 2, 0, auto.as_ref()).unwrap();
    let json = assert_round_trip(&subset);
    assert!(json.contains("highly_variable"), "{json}");
    let every = layered().pca(None, "X_new", 2, 0, None).unwrap();
    let json = assert_round_trip(&every);
    let back = Plan::from_json(&json).unwrap();
    let Plan::CrossCell(node) = back.as_ref() else {
        panic!("a cross-cell node");
    };
    assert!(matches!(
        node.params().op(),
        cytoplex_plan::CrossCellOp::Pca { features: None, .. }
    ));
}
