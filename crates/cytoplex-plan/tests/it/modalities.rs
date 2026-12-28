//! Issue #54: plans on the joint level of a store with modalities (format.md §2.2). Steps on
//! cells, embeddings and graphs are built as on any store; what needs features or a layer is
//! `CP-E131`, a plan is never written without its modalities, also after a `collect()` or
//! through its JSON, nor with other cells than they have (issue #56), and a modality is taken
//! only from a plan without steps, or after a `collect()` of steps that keep the cells.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use cytoplex_core::{AtlasSchema, CellExpr, FeatureIds};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{Matrix, Plan};

const ROOT: &str = r#"{
  "n_cells": 6,
  "n_features": 0,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {"columns": [
    {"name": "cell_id", "dtype": "String"},
    {"name": "keep", "dtype": "Boolean"}
  ]},
  "features": {"columns": [{"name": "feature_id", "dtype": "String"}]},
  "layers": [],
  "embeddings": [{"name": "X_joint", "axis": "cells", "width": 2, "dtype": "float32"}],
  "graphs": [],
  "modalities": [
    {"name": "rna", "same_cells": true},
    {"name": "protein", "same_cells": false}
  ]
}"#;

fn schema() -> AtlasSchema {
    serde_json::from_str(ROOT).unwrap()
}

fn root() -> Arc<Plan> {
    Plan::scan("cite.cpx", schema(), FeatureIds::default())
}

/// The atlas `collect()` gives for `plan`: the store it writes has no modalities.
fn collected(plan: &Arc<Plan>) -> Arc<Plan> {
    let mut written = plan.schema().clone();
    written.modalities.clear();
    let store = Plan::scan("/tmp/atlas.cpx", written, FeatureIds::default());
    plan.collected(&store).unwrap()
}

fn kept() -> Arc<Plan> {
    root().filter_cells(&CellExpr::column("keep")).unwrap()
}

fn code<T>(result: Result<T, CytoplexError>) -> &'static str {
    result.err().unwrap().code()
}

#[test]
fn what_needs_a_matrix_lists_the_modalities_of_the_scanned_store() {
    for plan in [root(), kept(), collected(&kept())] {
        let errors = [
            plan.input_layer("log1p", None).unwrap_err(),
            plan.input_layer("log1p", Some("counts")).unwrap_err(),
            plan.with_default_layer("counts").unwrap_err(),
            plan.select_features(["G1".to_owned()]).unwrap_err(),
            (plan.select_features_by_symbol(["CD3E".to_owned()])).unwrap_err(),
            Matrix::new(&plan, "counts").err().unwrap(),
            plan.resolve(&CellExpr::feature_values(None, "G1"))
                .unwrap_err(),
        ];
        for error in errors {
            assert_eq!(error.code(), "CP-E131", "{error}");
            let text = error.to_string();
            // Never the temporary store of `collect()`.
            assert!(text.contains("'cite.cpx'"), "{text}");
            assert!(text.contains("'rna', 'protein'"), "{text}");
            assert!(error.hint().contains("modality('rna')"), "{}", error.hint());
        }
    }
}

#[test]
fn an_unknown_column_says_that_modalities_have_their_own() {
    let error = root()
        .filter_cells(&CellExpr::column("n_counts"))
        .unwrap_err();
    assert_eq!(error.code(), "CP-E210");
    assert!(error.to_string().contains("'rna', 'protein'"), "{error}");
}

#[test]
fn a_modality_is_taken_only_from_a_plan_with_the_same_cells() {
    // After a `collect()` it is that of the store scanned.
    for plan in [root(), collected(&root()), collected(&collected(&root()))] {
        assert_eq!(plan.modality_scan("protein").unwrap().source(), "cite.cpx");
        let error = plan.modality_scan("RNA").unwrap_err();
        assert_eq!(error.code(), "CP-E132");
        assert!(
            error.to_string().contains("it has 'rna', 'protein'"),
            "{error}"
        );
    }
    for (plan, expected) in [
        (kept(), "has steps (filter_cells)"),
        (collected(&kept()), "filter_cells changed the cells"),
        (
            collected(&collected(&kept())),
            "filter_cells changed the cells",
        ),
    ] {
        let error = plan.modality_scan("rna").unwrap_err();
        assert_eq!(error.code(), "CP-E215");
        assert!(error.to_string().contains(expected), "{error}");
    }

    let mut plain = schema();
    plain.modalities.clear();
    let plain = Plan::scan("pbmc.cpx", plain, FeatureIds::default());
    assert_eq!(code(plain.modality_scan("rna")), "CP-E109");
    plain.check_one_matrix().unwrap();
    plain.check_no_modalities("sink_h5ad").unwrap();
    assert!(plain.kept_modalities().unwrap().is_none());
    let error = plain.check_h5mu("out.h5mu").unwrap_err();
    assert_eq!(error.code(), "CP-E135");
    assert!(error.to_string().contains("'pbmc.cpx'"), "{error}");
    assert!(error.hint().contains("sink_h5ad"), "{}", error.hint());
}

/// `plan`, read back from JSON, as a run sees it: rebased onto the store its `collect` wrote.
fn staged(plan: &Arc<Plan>) -> Arc<Plan> {
    let mut written = plan.root().schema().as_ref().clone();
    written.modalities.clear();
    let store = Plan::scan("/tmp/atlas.cpx", written, FeatureIds::default());
    plan.rebase(&store).unwrap()
}

#[test]
fn the_modalities_are_never_left_out_unnoticed() {
    let twice = collected(
        &collected(&kept())
            .filter_cells(&CellExpr::column("keep"))
            .unwrap(),
    );
    let same_cells = [root(), collected(&root()), collected(&collected(&root()))];
    let other_cells = [kept(), collected(&kept()), twice];
    let plans = (same_cells.into_iter().map(|plan| (plan, true)))
        .chain(other_cells.into_iter().map(|plan| (plan, false)));
    for (plan, keeps_cells) in plans {
        assert_eq!(plan.schema().modalities, schema().modalities);
        let read = Plan::from_json(&plan.to_json()).unwrap();
        assert_eq!(read.schema(), plan.schema());
        let staged = staged(&read);
        assert_eq!(staged.schema().modalities, schema().modalities);
        for plan in [plan, read, staged] {
            let error = plan.check_no_modalities("sink_h5ad").unwrap_err();
            assert_eq!(error.code(), "CP-E133");
            assert!(error.to_string().contains("'cite.cpx'"), "{error}");
            if keeps_cells {
                let store = plan.kept_modalities().unwrap().unwrap();
                assert_eq!(store.source(), "cite.cpx");
                assert_eq!(store.schema().modalities, schema().modalities);
                assert_eq!(plan.check_h5mu("out.h5mu").unwrap(), store);
                assert_eq!(code(plan.check_h5mu("")), "CP-E215");
                continue;
            }
            let error = plan.check_h5mu("out.h5mu").unwrap_err();
            assert_eq!(error.code(), "CP-E134");
            let error = plan.kept_modalities().unwrap_err();
            assert_eq!(error.code(), "CP-E134");
            assert!(error.to_string().contains("'cite.cpx'"), "{error}");
            assert!(error.to_string().contains("filter_cells"), "{error}");
        }
    }
}

#[test]
fn plan_json_round_trips() {
    for plan in [root(), kept()] {
        let text = plan.to_json();
        let read = Plan::from_json(&text).unwrap();
        assert_eq!(read, plan);
        assert_eq!(read.to_json(), text);
    }
    // The plan of one modality names it by its path.
    let mut one = schema();
    one.modalities.clear();
    let plan = Plan::scan("cite.cpx/modalities/rna", one, FeatureIds::default());
    let read = Plan::from_json(&plan.to_json()).unwrap();
    assert_eq!(read.root().source(), "cite.cpx/modalities/rna");
}

#[test]
fn a_json_with_a_bad_modality_list_is_refused() {
    let bad = [
        (r#"[{"name": "../x", "same_cells": true}]"#, "'../x'"),
        (
            r#"[{"name": "a", "same_cells": true}, {"name": "A", "same_cells": true}]"#,
            "twice",
        ),
    ];
    for (list, expected) in bad {
        let mut json: serde_json::Value = serde_json::from_str(&root().to_json()).unwrap();
        json["nodes"][0]["step"]["schema"]["modalities"] = serde_json::from_str(list).unwrap();
        let error = Plan::from_json(&json.to_string()).unwrap_err();
        assert_eq!(error.code(), "CP-E217");
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn the_display_lists_the_modalities() {
    let expected = "\
Atlas  6 cells × 2 modalities
├─ modalities
│  ├─ rna      the same cells
│  └─ protein  cells of its own
├─ cells
│  ├─ cell_id  String
│  └─ keep     Boolean
├─ embeddings
│  └─ X_joint  2 columns
└─ plan  scan";
    assert_eq!(root().display_text(), expected);
    assert_eq!(
        root().to_string(),
        "SCAN \"cite.cpx\" (6 cells x 0 features, modalities rna, protein)"
    );
    assert!(collected(&root()).display_text().contains("2 modalities"));
    assert!(root().display_html().contains(">modalities</span>"));
}
