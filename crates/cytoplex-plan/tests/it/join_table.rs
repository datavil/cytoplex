//! `join_cells` and `join_features` (issue #21): the node, its checks, its plan JSON and
//! cell filters moving below it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use cytoplex_core::{Axis, BinaryOp, CellExpr, ColumnDtype, Expr, Literal};
use cytoplex_plan::{
    JoinTable, JoinedColumn, JoinedValues, OptimizeOptions, Output, Plan, optimize,
    validate_plan_json,
};

use crate::support::{check_equal, scan};

fn ids(ids: &[&str]) -> Vec<String> {
    ids.iter().map(|id| (*id).to_owned()).collect()
}

fn column(name: &str, dtype: ColumnDtype, values: JoinedValues) -> JoinedColumn {
    JoinedColumn {
        name: name.to_owned(),
        dtype,
        values,
    }
}

fn labels(name: &str, values: &[Option<&str>]) -> JoinedColumn {
    let text: Vec<Option<String>> = values.iter().map(|v| v.map(str::to_owned)).collect();
    let values = JoinedValues::from_text(&text);
    let JoinedValues::Enum { categories, .. } = &values else {
        panic!("text is an Enum");
    };
    let n_categories = Some(categories.len() as u64);
    let dtype = ColumnDtype::Enum {
        n_categories,
        ordered: false,
    };
    column(name, dtype, values)
}

/// Every kind of value, with nulls, the extremes and floats JSON has no number for.
fn awkward() -> Vec<JoinedColumn> {
    use JoinedValues as V;
    vec![
        column(
            "flag",
            ColumnDtype::Boolean,
            V::Boolean(vec![Some(true), None]),
        ),
        column(
            "small",
            ColumnDtype::Int8,
            V::Integer(vec![Some(-128), Some(127)]),
        ),
        column(
            "low",
            ColumnDtype::Int64,
            V::Integer(vec![Some(i64::MIN), None]),
        ),
        column(
            "high",
            ColumnDtype::UInt64,
            V::Unsigned(vec![None, Some(u64::MAX)]),
        ),
        column(
            "single",
            ColumnDtype::Float32,
            V::Float(vec![Some(f64::from(0.1_f32)), Some(-0.0)]),
        ),
        column(
            "double",
            ColumnDtype::Float64,
            V::Float(vec![Some(0.1 + 0.2), Some(1.0)]),
        ),
        column(
            "infinite",
            ColumnDtype::Float64,
            V::Float(vec![Some(f64::INFINITY), Some(f64::NEG_INFINITY)]),
        ),
        column(
            "nan",
            ColumnDtype::Float64,
            V::Float(vec![Some(f64::NAN), None]),
        ),
        labels("label", &[Some("T \"cell\""), Some("B")]),
    ]
}

#[test]
fn adds_the_columns_and_reads_back_from_json() {
    for (axis, known) in [(Axis::Cells, "c3"), (Axis::Features, "G1")] {
        let plan = scan()
            .join_table(JoinTable::new(axis, ids(&[known, "other"]), awkward()))
            .unwrap();
        let schema = plan.output_schema();
        assert_eq!(
            schema.column(axis, "small").unwrap().dtype,
            ColumnDtype::Int8
        );
        assert!(plan.to_string().contains("\"label\" (2 IDs)"), "{plan}");
        let text = plan.to_json();
        let read = Plan::from_json(&text).unwrap();
        assert_eq!(read, plan);
        assert_eq!(read.to_json(), text);
        assert!(validate_plan_json(&text).is_empty());
    }
}

#[test]
fn bad_frames_are_refused_when_the_plan_is_built() {
    let score = || {
        column(
            "s",
            ColumnDtype::Float64,
            JoinedValues::Float(vec![None, None]),
        )
    };
    let join = |axis, names: &[&str], columns| {
        let error = scan()
            .join_table(JoinTable::new(axis, ids(names), columns))
            .unwrap_err();
        assert_eq!(error.code(), "CP-E215");
        error.to_string()
    };
    let cells = Axis::Cells;
    assert!(join(cells, &["c1", "c1"], vec![score()]).contains("'c1'"));
    assert!(join(cells, &["c1", "c2"], vec![]).contains("no column to add"));
    assert!(join(cells, &["c1"], vec![score()]).contains("2 values for 1 IDs"));
    assert!(join(cells, &["c1", "c2"], vec![score(), score()]).contains("two columns"));
    let empty = column("s", ColumnDtype::Float64, JoinedValues::Float(vec![]));
    assert!(join(cells, &[], vec![empty]).contains("no row"));
    for (axis, name) in [
        (cells, "cell_id"),
        (Axis::Features, "feature_id"),
        (Axis::Features, "symbol"),
    ] {
        let reserved = JoinedColumn {
            name: name.to_owned(),
            ..score()
        };
        assert!(join(axis, &["c1", "G1"], vec![reserved]).contains("reserved"));
    }
    let wide = column(
        "w",
        ColumnDtype::Int8,
        JoinedValues::Integer(vec![Some(128), None]),
    );
    assert!(join(cells, &["c1", "c2"], vec![wide]).contains("128"));
    let unmatched = join(Axis::Features, &["g1", "g2"], vec![score()]);
    assert!(
        unmatched.contains("'g1'") && unmatched.contains("'G0'"),
        "{unmatched}"
    );
}

#[test]
fn a_cell_filter_moves_below_unless_it_reads_the_column() {
    let joined = scan()
        .join_table(JoinTable::new(
            Axis::Cells,
            ids(&["c1", "c5", "nobody"]),
            vec![column(
                "extra",
                ColumnDtype::Float64,
                JoinedValues::Float(vec![Some(1.0), Some(-1.0), Some(9.0)]),
            )],
        ))
        .unwrap();
    for (name, moves) in [("score", true), ("extra", false)] {
        let predicate =
            Expr::binary(CellExpr::column(name), BinaryOp::Gt, Literal::Float(0.0)).unwrap();
        let plan = joined.filter_cells(&predicate).unwrap();
        let text = plan.optimize().to_string();
        let filter = text.find("FILTER").unwrap();
        assert_eq!(filter > text.find("JOIN_CELLS").unwrap(), moves, "{text}");
        let outputs = [Output::all(&plan)];
        let optimized = optimize(&outputs, OptimizeOptions::ALL);
        check_equal(&outputs, &optimized, OptimizeOptions::ALL).unwrap();
    }
}
