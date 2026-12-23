//! Task 6.19: the `aggregate` step in the logical plan.
//!
//! Its aggregated schema (cell table, one layer, centroids, bounds), the cell bound from
//! `metacells`, the build-time errors, the steps built on it (resolved against the new
//! schema, features removed below still removed), `explain` and the plan JSON across the
//! aggregate, `rebase` onto a written store, `peek` refused and the staged estimate.
//! Task 6.20: several `by` columns (`aggregate_by`): their schema, explain line, JSON
//! and errors.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use cytoplex_core::{
    Axis, BinaryOp, CellExpr, ColumnDtype, FeatureExpr, FeatureIds, LayerDtype, Literal,
};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{
    AggregateHow, DeviceRequest, HvgFlavor, Member, MemoryLimit, Metacells, Metric, NeighborSearch,
    Neighbors, PhysicalOptions, Plan, SparseMember,
};

const SCHEMA: &str = r#"{
  "n_cells": 6,
  "n_features": 3,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [
    {"name": "cell_id", "dtype": "String"},
    {"name": "sample", "dtype": "Enum", "n_categories": 2, "ordered": false},
    {"name": "plate", "dtype": "Int32"},
    {"name": "score", "dtype": "Float64"},
    {"name": "n_cells", "dtype": "Int64"}
  ]},
  "features": {"columns": [
    {"name": "feature_id", "dtype": "String"},
    {"name": "symbol", "dtype": "Enum", "n_categories": 3, "ordered": false}
  ]},
  "layers": [
    {"name": "counts", "dtype": "uint32", "nnz": 10},
    {"name": "log1p", "dtype": "float32", "nnz": 10}
  ],
  "embeddings": [
    {"name": "X_pca", "axis": "cells", "width": 2, "dtype": "float32"}
  ],
  "graphs": [
    {"name": "connectivities", "axis": "cells", "dtype": "float32", "nnz": 6}
  ]
}"#;

fn scan() -> Arc<Plan> {
    let feature_ids = FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned));
    Plan::scan(
        "cells.cpx",
        serde_json::from_str(SCHEMA).unwrap(),
        feature_ids,
    )
}

fn metacells(plan: &Arc<Plan>, n_metacells: u64) -> Arc<Plan> {
    plan.metacells(Metacells {
        embedding: "X_pca".to_owned(),
        n_components: None,
        n_metacells,
        epochs: 3,
        seed: 0,
        into: "metacells".to_owned(),
    })
    .unwrap()
}

/// `cell_column(name) > 1`.
fn gt(name: &str) -> CellExpr {
    CellExpr::binary(CellExpr::column(name), BinaryOp::Gt, Literal::Int(1)).unwrap()
}

fn column_names(plan: &Plan) -> Vec<String> {
    plan.schema()
        .cells
        .columns
        .iter()
        .map(|column| column.name.clone())
        .collect()
}

#[test]
fn the_aggregated_schema_has_the_groups_as_cells() {
    let plan = scan()
        .aggregate("sample", Some("counts"), AggregateHow::Sum)
        .unwrap();
    assert_eq!(column_names(&plan), ["cell_id", "sample", "n_cells"]);
    let schema = plan.output_schema();
    assert_eq!(schema.n_cells(), None, "the groups are known when it runs");
    assert_eq!(schema.atlas().n_cells, 2, "at most the sample's categories");
    assert_eq!(plan.known_groups(), Some(2));
    assert_eq!(schema.n_features(), Some(3));
    let layers = &schema.atlas().layers;
    assert_eq!(layers.len(), 1);
    assert_eq!(layers[0].name, "counts");
    assert_eq!(layers[0].dtype, LayerDtype::Uint32);
    assert_eq!(schema.nnz(&SparseMember::Layer("counts".to_owned())), None);
    assert!(schema.atlas().embeddings.is_empty());
    assert!(schema.atlas().graphs.is_empty());
    assert_eq!(plan.default_layer(), Some("counts"));
    assert_eq!(plan.changes_axis(), Some(Axis::Cells));
    assert_eq!(plan.name(), "AGGREGATE");
    assert_eq!(plan.features(), scan().features());
    let mean = scan()
        .aggregate("plate", Some("counts"), AggregateHow::Mean)
        .unwrap();
    assert_eq!(mean.schema().layers[0].dtype, LayerDtype::Float32);
    // Only a run counts the values of an integer column.
    assert_eq!(mean.schema().n_cells, 6);
    assert_eq!(mean.known_groups(), None);
    assert_eq!(scan().known_groups(), None);
    let by_id = scan()
        .aggregate("cell_id", Some("log1p"), AggregateHow::Sum)
        .unwrap();
    assert_eq!(column_names(&by_id), ["cell_id", "n_cells"]);
}

#[test]
fn metacells_bound_the_groups_and_keep_their_centroids() {
    let plan = metacells(&scan(), 2)
        .aggregate("metacells", Some("counts"), AggregateHow::Sum)
        .unwrap();
    let schema = plan.schema();
    assert_eq!(schema.n_cells, 2);
    assert_eq!(schema.layers[0].nnz, 6, "at most groups x features");
    assert_eq!(schema.embeddings.len(), 1);
    assert_eq!(schema.embeddings[0].name, "metacells_centroids");
    assert_eq!(schema.embeddings[0].width, 2);
    assert_eq!(
        schema.cells.columns[1].dtype,
        ColumnDtype::LABELS,
        "the label as the plan declares it"
    );
    // `neighbors` searches the centroids by default.
    assert_eq!(
        plan.embedding_or_default("neighbors", None).unwrap(),
        "metacells_centroids"
    );
    // A later step writing the label again ends the bound.
    let replaced = metacells(&scan(), 2)
        .with_cells([("metacells".to_owned(), CellExpr::column("plate"))])
        .unwrap()
        .aggregate("metacells", Some("counts"), AggregateHow::Sum)
        .unwrap();
    assert_eq!(replaced.schema().n_cells, 6);
}

#[test]
fn the_explain_line_shows_the_bound() {
    let plan = metacells(&scan(), 2)
        .aggregate("metacells", Some("counts"), AggregateHow::Sum)
        .unwrap();
    let text = plan.to_string();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[0],
        "AGGREGATE by=\"metacells\" \"counts\" how=sum keeps \"metacells_centroids\" \
         (<= 2 cells x 3 features)"
    );
    assert!(lines[1].starts_with("METACELLS"));
    assert!(lines[2].starts_with("SCAN"));
}

#[test]
fn build_errors_are_coded() {
    let plan = scan();
    let error = plan
        .aggregate("smaple", Some("counts"), AggregateHow::Sum)
        .unwrap_err();
    assert_eq!(error.code(), "CP-E210");
    assert!(error.to_string().contains("'sample'"), "{error}");
    let error = plan
        .aggregate("score", Some("counts"), AggregateHow::Sum)
        .unwrap_err();
    assert_eq!(error.code(), "CP-E215");
    assert!(error.to_string().contains("Float64"), "{error}");
    let error = plan
        .aggregate("n_cells", Some("counts"), AggregateHow::Sum)
        .unwrap_err();
    assert_eq!(error.code(), "CP-E215");
    let error = plan
        .aggregate("sample", Some("missing"), AggregateHow::Sum)
        .unwrap_err();
    assert_eq!(error.code(), "CP-E109");
    let error = plan
        .aggregate("sample", None, AggregateHow::Sum)
        .unwrap_err();
    assert_eq!(error.code(), "CP-E211");
    let error = AggregateHow::parse("median").unwrap_err();
    assert_eq!(error.code(), "CP-E215");
    assert!(matches!(error, CytoplexError::InvalidArgument { .. }));
}

#[test]
fn steps_after_it_resolve_against_the_groups() {
    let plan = scan()
        .select_features(vec!["G1".to_owned(), "G3".to_owned()])
        .unwrap()
        .aggregate("sample", Some("counts"), AggregateHow::Sum)
        .unwrap();
    // The cell table is the aggregate's: `plate` is gone, `n_cells` is there.
    assert_eq!(
        plan.filter_cells(&gt("plate")).unwrap_err().code(),
        "CP-E210"
    );
    plan.filter_cells(&gt("n_cells")).unwrap();
    // A feature removed below stays removed (R9).
    let error = plan
        .resolve(&cytoplex_core::CellExpr::feature_values(
            Some("counts".to_owned()),
            "G2",
        ))
        .unwrap_err();
    assert_eq!(error.code(), "CP-E203");
    // The other layers are gone.
    assert_eq!(
        plan.log1p(Some("log1p"), "x").unwrap_err().code(),
        "CP-E109"
    );
    // Another aggregate on top.
    let twice = plan.aggregate("sample", None, AggregateHow::Mean).unwrap();
    assert_eq!(twice.id().0, plan.id().0 + 1);
}

#[test]
fn several_columns_group_by_their_combinations() {
    let plan = metacells(&scan(), 2)
        .aggregate_by(
            &["sample", "metacells", "plate"],
            Some("counts"),
            AggregateHow::Sum,
        )
        .unwrap();
    assert_eq!(
        column_names(&plan),
        ["cell_id", "sample", "metacells", "plate", "n_cells"]
    );
    let by: Vec<&str> = plan
        .root()
        .aggregated()
        .unwrap()
        .by()
        .iter()
        .map(String::as_str)
        .collect();
    assert_eq!(by, ["sample", "metacells", "plate"]);
    // No centroids with several columns; the bound is the cells (plate is unbounded).
    assert!(plan.schema().embeddings.is_empty());
    let text = plan.to_string();
    assert!(
        text.lines()
            .next()
            .unwrap()
            .starts_with("AGGREGATE by=[\"sample\", \"metacells\", \"plate\"] \"counts\" how=sum"),
        "{text}"
    );
    let json = plan.to_json();
    assert!(
        json.contains(r#""by":["sample","metacells","plate"]"#),
        "{json}"
    );
    let back = Plan::from_json(&json).unwrap();
    assert_eq!(*back, *plan);
    // One column in a list is the single-column step.
    let one = scan()
        .aggregate_by(&["sample"], Some("counts"), AggregateHow::Sum)
        .unwrap();
    assert_eq!(
        *one,
        *scan()
            .aggregate("sample", Some("counts"), AggregateHow::Sum)
            .unwrap()
    );
}

#[test]
fn several_columns_errors_are_coded() {
    let plan = scan();
    let error = plan
        .aggregate_by(&[], Some("counts"), AggregateHow::Sum)
        .unwrap_err();
    assert_eq!(error.code(), "CP-E215");
    let error = plan
        .aggregate_by(&["sample", "sample"], Some("counts"), AggregateHow::Sum)
        .unwrap_err();
    assert_eq!(error.code(), "CP-E215");
    assert!(error.to_string().contains("sample"), "{error}");
    let error = plan
        .aggregate_by(&["sample", "score"], Some("counts"), AggregateHow::Sum)
        .unwrap_err();
    assert_eq!(error.code(), "CP-E215");
    let error = plan
        .aggregate_by(&["sample", "smaple"], Some("counts"), AggregateHow::Sum)
        .unwrap_err();
    assert_eq!(error.code(), "CP-E210");
}

#[test]
fn plan_json_round_trips_across_aggregates() {
    let plan = metacells(&scan(), 2)
        .aggregate("metacells", Some("counts"), AggregateHow::Sum)
        .unwrap()
        .neighbors(Neighbors {
            embedding: "metacells_centroids".to_owned(),
            n_components: None,
            n_neighbors: 2,
            metric: Metric::Euclidean,
            search: NeighborSearch::Exact,
            seed: 0,
            key: None,
        })
        .unwrap()
        .aggregate("cell_id", None, AggregateHow::Mean)
        .unwrap();
    let text = plan.to_json();
    assert!(
        text.contains(r#""method":"aggregate","by":"metacells""#),
        "{text}"
    );
    let back = Plan::from_json(&text).unwrap();
    assert_eq!(back.to_json(), text);
    assert_eq!(*back, *plan);
    assert_eq!(
        plan.staged_nodes()
            .map(|node| node.id().0)
            .collect::<Vec<_>>(),
        [4, 3, 2, 1, 0]
    );
}

/// The scan of the store the aggregation of [`scan`] by `sample` writes.
fn written_store() -> Arc<Plan> {
    let written: cytoplex_core::AtlasSchema = serde_json::from_str(
        r#"{
  "n_cells": 2, "n_features": 3,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [
    {"name": "cell_id", "dtype": "String"},
    {"name": "sample", "dtype": "Enum", "n_categories": 2, "ordered": false},
    {"name": "n_cells", "dtype": "Int64"}
  ]},
  "features": {"columns": [
    {"name": "feature_id", "dtype": "String"},
    {"name": "symbol", "dtype": "Enum", "n_categories": 3, "ordered": false}
  ]},
  "layers": [{"name": "counts", "dtype": "uint32", "nnz": 4}],
  "embeddings": [], "graphs": []
}"#,
    )
    .unwrap();
    Plan::scan(
        "aggregated.cpx",
        written,
        FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned)),
    )
}

#[test]
fn rebase_replays_the_steps_above_onto_the_written_store() {
    let plan = scan()
        .aggregate("sample", Some("counts"), AggregateHow::Sum)
        .unwrap()
        .filter_cells(&gt("n_cells"))
        .unwrap();
    let store = written_store();
    let rebased = plan.rebase(&store).unwrap();
    assert!(rebased.root().aggregated().is_none());
    assert_eq!(rebased.root().source(), "aggregated.cpx");
    let names: Vec<&str> = rebased.nodes().map(Plan::name).collect();
    assert_eq!(names, ["FILTER_CELLS", "SCAN"]);
    assert_eq!(rebased.default_layer(), Some("counts"));
    // What a sink records: the plan as built, under the IDs it was built with.
    let ids = |plan: &Plan| -> Vec<u64> { plan.nodes().map(|node| node.id().0).collect() };
    assert_eq!(ids(&rebased), [2, 1]);
    assert_eq!(ids(&rebased), ids(&plan));
    assert_eq!(rebased.to_json(), plan.to_json());
    // A step added to the rebased plan is in its JSON too.
    let more = |plan: &Arc<Plan>| plan.filter_cells(&gt("n_cells")).unwrap().to_json();
    assert_eq!(more(&rebased), more(&plan));
    // A plan over a store comes back as it is.
    assert!(Arc::ptr_eq(&store.rebase(&store).unwrap(), &store));
}

#[test]
fn the_last_on_decides_for_the_steps_on_both_sides_of_the_aggregate() {
    use DeviceRequest::{Auto, Cpu, Metal};
    let aggregate = |plan: &Arc<Plan>| {
        plan.aggregate("sample", Some("counts"), AggregateHow::Sum)
            .unwrap()
    };
    let on = |plan: &Arc<Plan>, device| plan.on_device(device).unwrap();
    let store = written_store();
    let before = aggregate(&on(&scan(), Metal));
    let after = on(&aggregate(&scan()), Metal);
    let both = on(&aggregate(&on(&scan(), Metal)), Cpu);
    let twice = on(&aggregate(&aggregate(&on(&scan(), Metal))), Auto);
    for (plan, device) in [
        (before, Metal),
        (after, Metal),
        (both, Cpu),
        (twice, Auto),
        (aggregate(&scan()), Cpu),
    ] {
        assert_eq!(plan.device_request(), device);
        assert_eq!(plan.rebase(&store).unwrap().device_request(), device);
        let mut first = plan;
        while let Some(input) = first.staging_input() {
            assert_eq!(input.device_request(), device);
            first = input;
        }
    }
    assert!(scan().staging_input().is_none());
}

#[test]
fn peek_is_refused_and_the_estimate_adds_the_input_run() {
    let input = metacells(&scan(), 2);
    let plan = input
        .aggregate("metacells", Some("counts"), AggregateHow::Sum)
        .unwrap();
    assert_eq!(plan.peek_output().unwrap_err().code(), "CP-E219");
    let options = PhysicalOptions::default();
    let staged = plan.staged_estimate(options);
    let above = plan.physical(options).estimate();
    assert!(staged.passes() > above.passes());
    assert!(staged.bytes_read() > above.bytes_read());
    // Its stages add up (issue #69).
    assert!(staged.process_memory() > above.process_memory());
    // A plan without an aggregate: the plain estimate.
    assert_eq!(
        input.staged_estimate(options),
        input.physical(options).estimate()
    );
}

/// Issue #2: a limit holds the aggregation too. It reads whole cell blocks, two at once or
/// one, and keeps 16 bytes per sum.
#[test]
fn a_limit_holds_the_aggregation() {
    let plan = scan()
        .aggregate("sample", Some("counts"), AggregateHow::Sum)
        .unwrap();
    let origin = plan.root().aggregated().unwrap();
    let mut input = scan().schema().clone();
    input.n_cells = 40_960;
    input.n_features = 2_000;
    input.layers[0].nnz = 10_000_000;
    let needed = |groups, blocks| {
        origin
            .estimate(&input, groups, 100, blocks)
            .process_memory()
    };
    let (two, one) = (needed(100, 2), needed(100, 1));
    assert!(one < two);
    let limit = |bytes: u64| MemoryLimit::new(bytes.try_into().unwrap());
    let within = |bytes| origin.blocks_within(&input, 100, 100, limit(bytes));
    assert_eq!(within(two).unwrap(), 2);
    assert_eq!(within(two - 1).unwrap(), 1);
    assert_eq!(within(one).unwrap(), 1);
    let error = within(one - 1).unwrap_err();
    assert!(
        matches!(error, CytoplexError::MemoryLimit { required_bytes, .. } if required_bytes == one),
        "{error}"
    );
    // Every group's row is held at once, at most as many sums as the layer's entries.
    let sums = |groups| origin.estimate(&input, groups, 100, 1).block_memory();
    assert_eq!(sums(100) - sums(0), 100 * 2_000 * 16);
    assert_eq!(sums(40_960) - sums(0), 10_000_000 * 16);
    // No number of groups needs less than none.
    assert!(needed(0, 1) < needed(1, 1));
    assert_eq!(origin.estimate(&input, 100, 100, 1).passes(), 0);
}

#[test]
fn stored_derived_feature_columns_are_dropped() {
    let mut schema: cytoplex_core::AtlasSchema = serde_json::from_str(SCHEMA).unwrap();
    let mut derived = cytoplex_core::ColumnSchema::new("n_detected", ColumnDtype::Int64);
    derived.lineage = Some(cytoplex_core::Lineage {
        layer: "counts".to_owned(),
        node: "n1".to_owned(),
    });
    schema.features.columns.push(derived);
    let feature_ids = FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned));
    let plan = Plan::scan("cells.cpx", schema, feature_ids)
        .aggregate("sample", Some("counts"), AggregateHow::Sum)
        .unwrap();
    let names: Vec<&str> = plan
        .schema()
        .features
        .columns
        .iter()
        .map(|column| column.name.as_str())
        .collect();
    assert_eq!(names, ["feature_id", "symbol"]);
    // The aggregation does not read it from its input either.
    let reads = plan.root().aggregated().unwrap().reads();
    assert!(!reads.contains(&Member::FeatureColumn("n_detected".to_owned())));
}

/// The feature column names of `plan`'s schema.
fn feature_columns(plan: &Plan) -> Vec<String> {
    let columns = &plan.schema().features.columns;
    columns.iter().map(|column| column.name.clone()).collect()
}

#[test]
fn highly_variable_genes_columns_are_dropped() {
    // Issue #16: the columns of `highly_variable_genes` describe the cells the groups
    // replace, in a lazy plan and in a live collected atlas.
    let schema: cytoplex_core::AtlasSchema = serde_json::from_str(SCHEMA).unwrap();
    let feature_ids = FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned));
    let hvg = Plan::scan("cells.cpx", schema, feature_ids.clone())
        .highly_variable_genes(Some("log1p"), HvgFlavor::Seurat, Some(2), None)
        .unwrap();
    assert!(feature_columns(&hvg).contains(&"highly_variable".to_owned()));
    let store = Plan::scan("collected.cpx", hvg.schema().clone(), feature_ids);
    let collected = hvg.collected(&store).unwrap();
    for input in [&hvg, &collected] {
        let plan = input
            .aggregate("sample", Some("counts"), AggregateHow::Sum)
            .unwrap();
        assert_eq!(feature_columns(&plan), ["feature_id", "symbol"]);
        // So `pca(features="auto")` on the groups uses every feature (issue #73).
        assert_eq!(plan.pca_auto_features(), None);
        let reads = plan.root().aggregated().unwrap().reads();
        assert!(!reads.contains(&Member::FeatureColumn("highly_variable".to_owned())));
    }
    // The recorded plan of a store before format 0.3: its `collect` step has no marks.
    let sunk = collected.recorded().unwrap();
    let marks = r#","from_cells":true"#;
    assert!(sunk.to_json().contains(marks));
    let old = Plan::from_json(&sunk.to_json().replace(marks, "")).unwrap();
    let plan = old
        .aggregate("sample", Some("counts"), AggregateHow::Sum)
        .unwrap();
    assert_eq!(feature_columns(&plan), ["feature_id", "symbol"]);
    // A column a later step wrote again is that step's and stays; the others go.
    let rewritten = hvg
        .with_features([("means".to_owned(), FeatureExpr::column("symbol"))])
        .unwrap()
        .aggregate("sample", Some("counts"), AggregateHow::Sum)
        .unwrap();
    assert_eq!(
        feature_columns(&rewritten),
        ["feature_id", "symbol", "means"]
    );
    // Run again on the groups, they describe the groups and are kept by a second step.
    let again = Plan::scan(
        "cells.cpx",
        serde_json::from_str(SCHEMA).unwrap(),
        FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned)),
    )
    .aggregate("sample", Some("counts"), AggregateHow::Sum)
    .unwrap()
    .highly_variable_genes(Some("counts"), HvgFlavor::SeuratV3, Some(2), None)
    .unwrap();
    assert!(feature_columns(&again).contains(&"highly_variable".to_owned()));
}
