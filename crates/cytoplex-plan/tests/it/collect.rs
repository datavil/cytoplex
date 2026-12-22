//! Issue #26: the plan of a collected atlas, and what a sink records of it.
//!
//! The live plan scans the temporary store as before; `recorded` puts the steps before the
//! collect in front of it, behind a `COLLECT` root with the IDs of the whole plan, across
//! aggregates and earlier collects. Its plan JSON reads back, a broken `collect` step is
//! refused, and `rebase`, `peek`, the device and the staged estimate of a replay.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use cytoplex_core::{BinaryOp, CellExpr, FeatureIds, Literal};
use cytoplex_plan::{AggregateHow, DeviceRequest, PhysicalOptions, Plan, validate_plan_json};
use serde_json::{Value, json};

fn store(name: &str, n_cells: u64) -> Arc<Plan> {
    let schema = json!({
        "n_cells": n_cells, "n_features": 3,
        "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
        "cells": {"columns": [
            {"name": "cell_id", "dtype": "String"},
            {"name": "sample", "dtype": "Enum", "n_categories": 2, "ordered": false},
            {"name": "score", "dtype": "Float64"}
        ]},
        "features": {"columns": [{"name": "feature_id", "dtype": "String"}]},
        "layers": [{"name": "counts", "dtype": "uint32", "nnz": 10}],
        "embeddings": [], "graphs": []
    });
    let feature_ids = FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned));
    Plan::scan(name, serde_json::from_value(schema).unwrap(), feature_ids)
}

fn kept(plan: &Arc<Plan>) -> Arc<Plan> {
    let score = CellExpr::binary(CellExpr::column("score"), BinaryOp::Gt, Literal::Int(1));
    plan.filter_cells(&score.unwrap()).unwrap()
}

/// `plan` collected into a store of 4 cells at `name`.
fn collected(plan: &Arc<Plan>, name: &str) -> Arc<Plan> {
    plan.collected(&store(name, 4)).unwrap()
}

fn log1p(plan: &Arc<Plan>) -> Arc<Plan> {
    plan.log1p(Some("counts"), "log1p").unwrap()
}

/// Method and ID of every node of `plan`, from the scan up.
fn steps(plan: &Plan) -> Vec<(&'static str, u64)> {
    let mut steps: Vec<_> = plan
        .staged_nodes()
        .map(|node| (node.node().method(), node.id().0))
        .collect();
    steps.reverse();
    steps
}

#[test]
fn a_live_collected_plan_is_the_scan_of_its_store() {
    let live = log1p(&collected(&kept(&store("cells.cpx", 6)), "temporary.cpx"));
    let plain = log1p(&store("temporary.cpx", 4));
    assert_eq!(live.to_string(), plain.to_string());
    assert_eq!(live.to_json(), plain.to_json());
    assert_eq!(steps(&live), [("scan", 0), ("log1p", 1)]);
    assert!(live.root().is_stored());
    assert!(live.staging_input().is_none());
    // A plan without a collect is recorded as it is.
    assert!(Arc::ptr_eq(&plain.recorded().unwrap(), &plain));
}

#[test]
fn the_record_has_the_steps_of_both_sides() {
    let before = kept(&store("cells.cpx", 6));
    let recorded = log1p(&collected(&before, "temporary.cpx"))
        .recorded()
        .unwrap();
    assert_eq!(
        steps(&recorded),
        [
            ("scan", 0),
            ("filter_cells", 1),
            ("collect", 2),
            ("log1p", 3)
        ]
    );
    assert!(
        recorded
            .to_string()
            .contains("COLLECT (4 cells x 3 features)")
    );
    let json = recorded.to_json();
    assert!(!json.contains("temporary.cpx"), "{json}");
    assert_eq!(validate_plan_json(&json), []);
    let back = Plan::from_json(&json).unwrap();
    assert_eq!(*back, *recorded);
    assert_eq!(back.to_json(), json);
    // The record of a record is itself: nothing in it is live.
    assert!(Arc::ptr_eq(&back.recorded().unwrap(), &back));
}

#[test]
fn collects_and_aggregates_nest() {
    let once = collected(&kept(&store("cells.cpx", 6)), "first.cpx");
    let grouped = log1p(&once)
        .aggregate("sample", Some("counts"), AggregateHow::Sum)
        .unwrap();
    let twice = log1p(&collected(
        &kept(&collected(&grouped, "second.cpx")),
        "third.cpx",
    ));
    let recorded = twice.recorded().unwrap();
    let methods = [
        "scan",
        "filter_cells",
        "collect",
        "log1p",
        "aggregate",
        "collect",
        "filter_cells",
        "collect",
        "log1p",
    ];
    let numbered: Vec<_> = methods.into_iter().zip(0..).collect();
    assert_eq!(steps(&recorded), numbered);
    let back = Plan::from_json(&recorded.to_json()).unwrap();
    assert_eq!(*back, *recorded);

    // An aggregate over a live collected atlas, rebased for its run.
    let group_schema = grouped.root().schema();
    let written = Plan::scan(
        "groups.cpx",
        group_schema.as_ref().clone(),
        FeatureIds::new(["G1", "G2", "G3"].map(str::to_owned)),
    );
    let run = grouped.rebase(&written).unwrap();
    assert_eq!(run.id().0, 2);
    assert_eq!(
        run.recorded().unwrap().to_json(),
        grouped.recorded().unwrap().to_json()
    );
    assert_eq!(run.recorded().unwrap().id().0, 4);
}

#[test]
fn a_replay_is_rebased_onto_the_store_it_wrote() {
    let before = kept(&store("cells.cpx", 6));
    let recorded = log1p(&collected(&before, "temporary.cpx"))
        .recorded()
        .unwrap();
    assert!(!recorded.root().is_stored());
    assert!(recorded.peek_output().is_err());
    let first = recorded.staging_input().unwrap();
    assert_eq!(first.to_json(), before.to_json());

    let run = recorded.rebase(&store("again.cpx", 4)).unwrap();
    assert!(run.root().is_stored());
    assert_eq!(run.root().source(), "again.cpx");
    assert_eq!(run.id().0, 3);
    assert_eq!(run.recorded().unwrap().to_json(), recorded.to_json());
    // The plan below was edited: the record has the store really written.
    let other = recorded.rebase(&store("again.cpx", 3)).unwrap();
    let json: Value = serde_json::from_str(&other.recorded().unwrap().to_json()).unwrap();
    assert_eq!(json["nodes"][2]["step"]["schema"]["n_cells"], 3);

    let options = PhysicalOptions::default();
    let staged = recorded.staged_estimate(options);
    assert!(staged.passes() > run.physical(options).estimate().passes());
}

#[test]
fn the_steps_before_a_collect_keep_their_device() {
    let before = store("cells.cpx", 6)
        .on_device(DeviceRequest::Auto)
        .unwrap();
    let recorded = log1p(&collected(&before, "temporary.cpx"))
        .recorded()
        .unwrap();
    // As the live plan: a new chain, on the CPU.
    assert_eq!(recorded.device_request(), DeviceRequest::Cpu);
    let later = recorded.on_device(DeviceRequest::Metal).unwrap();
    let first = later.staging_input().unwrap();
    assert_eq!(first.device_request(), DeviceRequest::Auto);
}

#[test]
fn a_broken_collect_step_is_refused() {
    let recorded = collected(&kept(&store("cells.cpx", 6)), "temporary.cpx")
        .recorded()
        .unwrap();
    let edited = |edit: fn(&mut Value)| {
        let mut json: Value = serde_json::from_str(&recorded.to_json()).unwrap();
        edit(&mut json["nodes"][2]["step"]);
        json.to_string()
    };
    let cases = [
        (
            edited(|step| step["feature_ids"] = json!(["G1", "G2"])),
            "node 2 (collect): it lists 2 feature IDs",
        ),
        (
            edited(|step| step["feature_ids"] = json!(["G1", "G1", "G3"])),
            "not unique",
        ),
        (
            edited(|step| step["symbols"] = json!(["TBCE"])),
            "1 symbols for 3 features",
        ),
        (
            edited(|step| step["schema"]["tiling"]["feature_block_size"] = json!(0)),
            "feature_block_size = 0",
        ),
        (edited(|step| step["source"] = json!("x")), "unknown field"),
    ];
    for (text, expected) in cases {
        let error = Plan::from_json(&text).unwrap_err();
        assert_eq!(error.code(), "CP-E217", "{expected}: {error}");
        assert!(error.to_string().contains(expected), "{expected}: {error}");
        assert!(!validate_plan_json(&text).is_empty(), "{expected}");
    }
    let mut json: Value = serde_json::from_str(&recorded.to_json()).unwrap();
    json["nodes"][1]["step"] = json!({"method": "sink_zarr", "path": "out.cpx"});
    let error = Plan::from_json(&json.to_string()).unwrap_err();
    assert_eq!(error.code(), "CP-E216");
}
