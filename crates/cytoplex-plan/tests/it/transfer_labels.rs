//! Issue #88: the plan node of `transfer_labels`: what it writes, what it refuses, the
//! names it chooses, which stores a sink may not write over, and what
//! `OriginSearch` says about the PCA of a reference.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use cytoplex_core::{Axis, ColumnDtype};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{
    CrossCellOp, EmbeddingInput, EmbeddingOrigin, LabelReference, OriginSearch, Plan,
    ReferenceScaling, TransferLabels,
};

use crate::support::scan;

/// A reference whose PCA uses `features`.
fn reference(features: &[&str]) -> LabelReference {
    LabelReference::new(
        "ref.cpx".to_owned(),
        40,
        9,
        ("kind".to_owned(), vec!["b".to_owned(), "a".to_owned()]),
        ("X_ref".to_owned(), "X_ref_loadings".to_owned(), 2),
        ("log1p".to_owned(), None),
        features.iter().map(|&id| id.to_owned()).collect(),
        9,
    )
}

fn params(features: &[&str]) -> TransferLabels {
    TransferLabels::new(Arc::new(reference(features)))
}

fn transfer(plan: &Arc<Plan>, params: TransferLabels) -> Result<Arc<Plan>, CytoplexError> {
    plan.transfer_labels(Some("log1p"), params)
}

#[test]
fn writes_two_columns_and_an_embedding() {
    let plan = transfer(&scan(), params(&["G1", "G2"])).unwrap();
    let schema = plan.schema();
    let dtype = |name: &str| {
        let mut columns = schema.cells.columns.iter();
        columns.find(|c| c.name == name).unwrap().dtype
    };
    assert_eq!(
        dtype("kind"),
        ColumnDtype::Enum {
            n_categories: Some(2),
            ordered: false
        }
    );
    assert_eq!(dtype("kind_confidence"), ColumnDtype::Float32);
    let embedding = schema.embeddings.iter().find(|e| e.name == "X_ref");
    let embedding = embedding.unwrap();
    assert_eq!((embedding.axis, embedding.width), (Axis::Cells, 2));
}

#[test]
fn features_are_counted_after_filters_and_too_few_are_refused() {
    let some = params(&["G1", "G2", "H1", "H2"]);
    let half = |min_overlap| TransferLabels {
        min_overlap,
        ..some.clone()
    };
    let plan = transfer(&scan(), half(0.5)).unwrap();
    let Plan::CrossCell(step) = &*plan else {
        panic!("a cross-cell step")
    };
    let CrossCellOp::TransferLabels { params, .. } = step.params().op() else {
        panic!("transfer_labels")
    };
    assert_eq!(params.n_present, 2);
    assert!(plan.to_string().contains("features=2/4"), "{plan}");

    let error = transfer(&scan(), half(0.51)).unwrap_err();
    assert_eq!(error.code(), "CP-E224");
    let text = error.to_string();
    assert!(text.contains("'H1', 'H2'"), "{text}");

    let selected = scan().select_features(["G1".to_owned()]).unwrap();
    assert_eq!(
        transfer(&selected, half(0.5)).unwrap_err().code(),
        "CP-E224"
    );
    // None at all is refused whatever the share.
    let error = transfer(&scan(), {
        TransferLabels {
            min_overlap: 0.0,
            ..self::params(&["H1", "H2", "H3", "H4"])
        }
    })
    .unwrap_err();
    assert_eq!(error.code(), "CP-E224");
    assert!(error.to_string().contains("'H3', ..."), "{error}");
}

#[test]
fn arguments_out_of_range_are_refused() {
    let base = params(&["G1"]);
    let refused = |params: TransferLabels| {
        let error = transfer(&scan(), params).unwrap_err();
        assert_eq!(error.code(), "CP-E215", "{error}");
    };
    for n_neighbors in [0, 41] {
        refused(TransferLabels {
            n_neighbors,
            ..base.clone()
        });
    }
    for n_components in [Some(0), Some(3)] {
        refused(TransferLabels {
            n_components,
            ..base.clone()
        });
    }
    for min_overlap in [-0.1, 1.1, f64::NAN] {
        refused(TransferLabels {
            min_overlap,
            ..base.clone()
        });
    }
    // A layer scaled to the plan's own cells.
    let scaled = scan().scale(Some("log1p"), "scaled", true, None).unwrap();
    let error = scaled.transfer_labels(Some("scaled"), base).unwrap_err();
    assert_eq!(error.code(), "CP-E215");
    assert!(error.to_string().contains("scale fitted"), "{error}");
}

#[test]
fn default_names_do_not_replace_members() {
    let found = reference(&["G1"]);
    let names = scan().transferred_names(&found, None, None).unwrap();
    assert_eq!(names, ("kind".to_owned(), "X_ref".to_owned()));
    let once = transfer(&scan(), params(&["G1"])).unwrap();
    let error = once.transferred_names(&found, None, None).unwrap_err();
    assert_eq!(error.code(), "CP-E220");
    let error = once.transferred_names(&found, Some("kind"), None);
    let error = error.unwrap_err();
    assert_eq!(error.code(), "CP-E215");
    assert!(error.to_string().contains("'X_ref'"), "{error}");
    let names = once.transferred_names(&found, Some("kind"), Some("X_ref"));
    assert_eq!(names.unwrap(), ("kind".to_owned(), "X_ref".to_owned()));
}

#[test]
fn the_reference_is_an_input_of_the_plan() {
    let plan = transfer(&scan(), params(&["G1"])).unwrap();
    let plan = plan.with_default_layer("counts").unwrap();
    let inputs: Vec<&str> = plan.inputs().collect();
    assert_eq!(inputs, ["synthetic.cpx", "ref.cpx"]);
}

#[test]
fn embedding_origin_names_the_layer_a_pca_was_computed_on() {
    let base = scan();
    let input = |plan: &Arc<Plan>, name: &str| OriginSearch::new(name).through(plan);
    // The store's own embedding: no step says.
    assert_eq!(input(&base, "X_pca"), None);
    let pca = |plan: &Arc<Plan>, layer: &str| plan.pca(Some(layer), "X", 2, 0, None).unwrap();
    let plain = pca(&base, "log1p");
    // The PCA is found; its layer was in the store, whose own plan is next.
    let mut search = OriginSearch::new("X");
    assert_eq!(search.through(&plain), None);
    assert_eq!(search.layer(), Some("log1p"));
    let logged = base.log1p(Some("counts"), "fresh").unwrap();
    let expected = EmbeddingInput {
        layer: "fresh".to_owned(),
        scaling: None,
    };
    assert_eq!(
        input(&pca(&logged, "fresh"), "X"),
        Some(EmbeddingOrigin::Pca(expected))
    );

    let scaled = base
        .scale(Some("log1p"), "scaled", false, Some(3.0))
        .unwrap();
    let expected = EmbeddingInput {
        layer: "log1p".to_owned(),
        scaling: Some(ReferenceScaling {
            zero_center: false,
            max_value: Some(3.0),
        }),
    };
    assert_eq!(
        input(&pca(&scaled, "scaled"), "X"),
        Some(EmbeddingOrigin::Pca(expected))
    );

    // The layer scaled in place, replaced after the PCA, or fitted to the cells.
    let in_place = base.scale(Some("log1p"), "log1p", true, None).unwrap();
    let replaced = plain.log1p(Some("counts"), "log1p").unwrap();
    let fitted = base
        .normalize_pearson_residuals(Some("counts"), "residuals", 100.0, None)
        .unwrap();
    for (plan, text) in [
        (pca(&in_place, "log1p"), "was replaced"),
        (replaced, "a later step replaced"),
        (pca(&fitted, "residuals"), "fitted to the reference's own"),
    ] {
        let Some(EmbeddingOrigin::NotProjectable(problem)) = input(&plan, "X") else {
            panic!("{text}")
        };
        assert!(problem.contains(text), "{problem}");
    }
}
