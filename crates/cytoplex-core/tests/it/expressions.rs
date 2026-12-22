//! Task 3.3: typed expressions. Dtype kinds through operations, `CP-E205` on wrong
//! operands, `CP-E202` text for mixed axes, Python code rendering, and lowering of
//! metadata-only expressions to Polars (evaluated on a frame, not just built).
#![allow(clippy::unwrap_used)]

use cytoplex_core::{
    BinaryOp, CellExpr, ExprDtype, ExprNode, FeatureExpr, Literal, Source, StrFunction, mixed_axes,
};
use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, IntoLazy, NamedFrom, Series, col};

fn n_features() -> CellExpr {
    CellExpr::column("n_features")
}

fn gt(expr: &CellExpr, value: i64) -> CellExpr {
    CellExpr::binary(expr.clone(), BinaryOp::Gt, Literal::Int(value)).unwrap()
}

#[test]
fn sources_carry_their_tag_and_dtype() {
    let column = n_features();
    assert_eq!(column.dtype(), ExprDtype::Unknown);
    assert_eq!(
        **column.node(),
        ExprNode::Source(Source::Column {
            name: "n_features".to_owned()
        })
    );
    let expression = CellExpr::feature_values(Some("log1p".to_owned()), "CD3E");
    assert_eq!(expression.dtype(), ExprDtype::Numeric);
    assert!(!expression.is_metadata_only());
    assert_eq!(expression.to_string(), "col('CD3E', layer='log1p')");
    let profile = FeatureExpr::cell_values(None, "AAAC-1");
    assert_eq!(profile.dtype(), ExprDtype::Numeric);
    assert_eq!(profile.to_string(), "col('AAAC-1')");
    let embedding = FeatureExpr::embedding("pca", 3);
    assert_eq!(embedding.dtype(), ExprDtype::Numeric);
    assert_eq!(embedding.to_string(), "feature_embedding('pca', 3)");
    assert_eq!(
        CellExpr::embedding("umap", 0).to_string(),
        "cell_embedding('umap', 0)"
    );
    assert!(embedding.to_polars().is_none());
}

#[test]
fn operations_set_the_result_dtype() {
    let numeric = CellExpr::binary(n_features(), BinaryOp::Add, Literal::Int(1)).unwrap();
    assert_eq!(numeric.dtype(), ExprDtype::Numeric);
    let boolean = gt(&n_features(), 200);
    assert_eq!(boolean.dtype(), ExprDtype::Boolean);
    let both = CellExpr::binary(boolean.clone(), BinaryOp::And, boolean.clone()).unwrap();
    assert_eq!(both.dtype(), ExprDtype::Boolean);
    assert_eq!(both.not().unwrap().dtype(), ExprDtype::Boolean);
    let prefix = CellExpr::column("symbol")
        .str(StrFunction::StartsWith("MT-".to_owned()))
        .unwrap();
    assert_eq!(prefix.dtype(), ExprDtype::Boolean);
}

#[test]
fn operations_leave_their_inputs_unchanged() {
    let column = n_features();
    let before = column.clone();
    let _ = gt(&column, 1);
    assert_eq!(column, before);
}

fn assert_operand_error(error: CytoplexError, operation: &str, got: &str, operand: &str) {
    assert_eq!(error.code(), "CP-E205", "{error}");
    match error {
        CytoplexError::ExpressionOperand {
            operation: actual_operation,
            got: actual_got,
            operand: actual_operand,
            ..
        } => {
            assert_eq!(actual_operation, operation);
            assert_eq!(actual_got, got);
            assert_eq!(actual_operand, operand);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn str_on_a_numeric_expression_is_ky_e205() {
    let numeric = CellExpr::binary(n_features(), BinaryOp::Add, Literal::Int(1)).unwrap();
    let error = numeric
        .str(StrFunction::StartsWith("MT-".to_owned()))
        .unwrap_err();
    assert_operand_error(
        error,
        "str.starts_with",
        "a numeric expression",
        "cell_column('n_features') + 1",
    );
}

#[test]
fn wrong_operand_kinds_are_ky_e205() {
    let boolean = gt(&n_features(), 200);
    assert_operand_error(
        CellExpr::binary(boolean.clone(), BinaryOp::Add, Literal::Int(1)).unwrap_err(),
        "+",
        "a boolean expression",
        "cell_column('n_features') > 200",
    );
    assert_operand_error(
        CellExpr::binary(n_features(), BinaryOp::Mul, Literal::String("a".to_owned())).unwrap_err(),
        "*",
        "a string value",
        "'a'",
    );
    let numeric = CellExpr::feature_values(None, "CD3E");
    assert_operand_error(
        CellExpr::binary(numeric.clone(), BinaryOp::And, boolean.clone()).unwrap_err(),
        "&",
        "a numeric expression",
        "col('CD3E')",
    );
    assert_operand_error(
        numeric.not().unwrap_err(),
        "~",
        "a numeric expression",
        "col('CD3E')",
    );
    // Ordering booleans is not accepted.
    assert_operand_error(
        CellExpr::binary(boolean.clone(), BinaryOp::Lt, Literal::Boolean(true)).unwrap_err(),
        "<",
        "a boolean expression",
        "cell_column('n_features') > 200",
    );
}

#[test]
fn comparing_different_kinds_is_ky_e205_and_blames_the_literal() {
    let numeric = CellExpr::feature_values(None, "CD3E");
    let error = CellExpr::binary(
        Literal::String("x".to_owned()),
        BinaryOp::Eq,
        numeric.clone(),
    )
    .unwrap_err();
    assert_operand_error(error, "==", "a string value", "'x'");
    let error = CellExpr::binary(numeric, BinaryOp::Eq, Literal::Boolean(false)).unwrap_err();
    match &error {
        CytoplexError::ExpressionOperand { accepted, .. } => {
            assert_eq!(accepted, "a numeric operand, like the other side");
        }
        other => panic!("unexpected {other:?}"),
    }
    // An unknown column is checked when the plan resolves it, not here.
    assert!(CellExpr::binary(n_features(), BinaryOp::Eq, Literal::String("x".to_owned())).is_ok());
}

#[test]
fn mixed_axes_is_ky_e202_with_both_sides() {
    let cell = gt(&n_features(), 200);
    let feature = FeatureExpr::column("highly_variable");
    let error = mixed_axes("&", &cell, &feature);
    assert_eq!(error.code(), "CP-E202");
    assert_eq!(
        error.to_string(),
        "CP-E202: '&' mixes a cell expression (cell_column('n_features') > 200) with a feature \
         expression (feature_column('highly_variable'))"
    );
}

#[test]
fn display_parenthesizes_nested_operations_and_escapes_strings() {
    let left = gt(&n_features(), 200);
    let right = CellExpr::column("it's \\ odd")
        .str(StrFunction::EndsWith("x\n".to_owned()))
        .unwrap();
    let both = CellExpr::binary(left, BinaryOp::And, right).unwrap();
    assert_eq!(
        both.not().unwrap().to_string(),
        "~((cell_column('n_features') > 200) & cell_column('it\\'s \\\\ odd').str.ends_with('x\\n'))"
    );
    let reversed = CellExpr::binary(Literal::Float(1.5), BinaryOp::Sub, n_features()).unwrap();
    assert_eq!(reversed.to_string(), "1.5 - cell_column('n_features')");
    let nan = CellExpr::binary(n_features(), BinaryOp::Lt, Literal::Float(f64::NAN)).unwrap();
    assert_eq!(nan.to_string(), "cell_column('n_features') < float('nan')");
    let negated = CellExpr::column("flag").not().unwrap();
    assert_eq!(negated.to_string(), "~cell_column('flag')");
}

#[test]
fn metadata_expressions_lower_to_polars_and_evaluate() {
    let frame = DataFrame::new_infer_height(vec![
        Series::new("n_features".into(), &[100_i64, 250, 300, 900]).into(),
        Series::new("symbol".into(), &["MT-CO1", "CD3E", "MT-ND1", "CD4"]).into(),
        Series::new("doublet".into(), &[false, false, true, false]).into(),
    ])
    .unwrap();
    // (n_features / 2 > 120) & ~doublet & ~symbol.str.starts_with("MT-"), plus n_features - 1 >= 899
    let half = CellExpr::binary(n_features(), BinaryOp::Div, Literal::Int(2)).unwrap();
    let many = CellExpr::binary(half, BinaryOp::Gt, Literal::Int(120)).unwrap();
    let single = CellExpr::column("doublet").not().unwrap();
    let mito = CellExpr::column("symbol")
        .str(StrFunction::StartsWith("MT-".to_owned()))
        .unwrap()
        .not()
        .unwrap();
    let keep = CellExpr::binary(
        CellExpr::binary(many, BinaryOp::And, single).unwrap(),
        BinaryOp::And,
        mito,
    )
    .unwrap();
    let last = CellExpr::binary(
        CellExpr::binary(n_features(), BinaryOp::Sub, Literal::Int(1)).unwrap(),
        BinaryOp::GtEq,
        Literal::Int(899),
    )
    .unwrap();
    let either = CellExpr::binary(keep.clone(), BinaryOp::Or, last).unwrap();
    assert!(either.is_metadata_only());

    let kept = frame
        .clone()
        .lazy()
        .filter(keep.to_polars().unwrap())
        .select([col("symbol")])
        .collect()
        .unwrap();
    let symbols: Vec<Option<&str>> = kept
        .column("symbol")
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .collect();
    assert_eq!(symbols, [Some("CD3E"), Some("CD4")]);

    let ends = CellExpr::column("symbol")
        .str(StrFunction::EndsWith("1".to_owned()))
        .unwrap();
    let not_equal = CellExpr::binary(
        CellExpr::column("symbol"),
        BinaryOp::NotEq,
        Literal::String("CD4".to_owned()),
    )
    .unwrap();
    let both = CellExpr::binary(ends, BinaryOp::And, not_equal).unwrap();
    let kept = frame
        .lazy()
        .filter(both.to_polars().unwrap())
        .collect()
        .unwrap();
    assert_eq!(kept.height(), 2);
}

#[test]
fn true_division_of_integers_gives_floats() {
    let frame =
        DataFrame::new_infer_height(vec![Series::new("n".into(), &[3_i64, 4]).into()]).unwrap();
    let half = CellExpr::binary(CellExpr::column("n"), BinaryOp::Div, Literal::Int(2)).unwrap();
    let out = frame
        .lazy()
        .select([half.to_polars().unwrap()])
        .collect()
        .unwrap();
    let values: Vec<Option<f64>> = out.column("n").unwrap().f64().unwrap().iter().collect();
    assert_eq!(values, [Some(1.5), Some(2.0)]);
}

#[test]
fn matrix_sources_inside_an_operation_do_not_lower() {
    let mixed = CellExpr::binary(
        CellExpr::feature_values(None, "CD3E"),
        BinaryOp::Gt,
        CellExpr::column("threshold"),
    )
    .unwrap();
    assert!(!mixed.is_metadata_only());
    assert!(mixed.to_polars().is_none());
}

#[test]
fn column_dtypes_map_to_kinds() {
    use cytoplex_core::ColumnDtype;
    assert_eq!(ExprDtype::of_column(ColumnDtype::UInt8), ExprDtype::Numeric);
    assert_eq!(
        ExprDtype::of_column(ColumnDtype::Float64),
        ExprDtype::Numeric
    );
    assert_eq!(
        ExprDtype::of_column(ColumnDtype::Boolean),
        ExprDtype::Boolean
    );
    assert_eq!(ExprDtype::of_column(ColumnDtype::String), ExprDtype::String);
    assert_eq!(
        ExprDtype::of_column(ColumnDtype::Enum {
            n_categories: Some(3),
            ordered: false
        }),
        ExprDtype::String
    );
}

#[test]
fn trees_deeper_than_the_limit_are_ky_e207() {
    use cytoplex_core::MAX_EXPR_DEPTH;
    let mut expr = n_features();
    for _ in 1..MAX_EXPR_DEPTH {
        expr = CellExpr::binary(expr, BinaryOp::Add, Literal::Int(1)).unwrap();
    }
    assert_eq!(expr.depth(), MAX_EXPR_DEPTH);
    let error = CellExpr::binary(Literal::Int(1), BinaryOp::Sub, expr.clone()).unwrap_err();
    assert_eq!(error.code(), "CP-E207");
    assert_eq!(
        error.to_string(),
        "CP-E207: '-' would make an expression 1001 levels deep; the limit is 1000"
    );
    let boolean = CellExpr::binary(expr.clone(), BinaryOp::Gt, Literal::Int(0));
    assert_eq!(boolean.unwrap_err().code(), "CP-E207");
    // The deepest tree renders, lowers and drops on a small (512 KiB) thread stack.
    let handle = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(move || {
            let text = expr.to_string();
            let lowered = expr.to_polars().is_some();
            drop(expr);
            (text.len(), lowered)
        })
        .unwrap();
    let (length, lowered) = handle.join().unwrap();
    assert!(length > 4000);
    assert!(lowered);
}

#[test]
fn non_printable_characters_are_escaped() {
    let column = CellExpr::column("a\0b\u{1b}\u{2028}\u{a0}\u{200b}\u{7f}é\u{1F600} z");
    assert_eq!(
        column.to_string(),
        "cell_column('a\\x00b\\x1b\\u2028\\xa0\\u200b\\x7fé\u{1F600} z')"
    );
}

#[test]
fn str_functions_work_on_categorical_columns() {
    use polars::prelude::{DataType, FrozenCategories, NamedFrom as _};
    let symbols = Series::new("symbol".into(), &["MT-CO1", "CD3E", "MT-ND1"]);
    let categories = FrozenCategories::new(["CD3E", "MT-CO1", "MT-ND1"]).unwrap();
    let enum_symbols = symbols
        .cast(&DataType::from_frozen_categories(categories))
        .unwrap();
    let frame = DataFrame::new_infer_height(vec![enum_symbols.into()]).unwrap();
    let mito = CellExpr::column("symbol")
        .str(StrFunction::StartsWith("MT-".to_owned()))
        .unwrap();
    let kept = frame
        .lazy()
        .filter(mito.to_polars().unwrap())
        .collect()
        .unwrap();
    assert_eq!(kept.height(), 2);
}

fn text(values: &[&str]) -> Vec<Literal> {
    values
        .iter()
        .map(|value| Literal::String((*value).to_owned()))
        .collect()
}

fn pairs(names: &[(&str, &str)]) -> Vec<(String, String)> {
    names
        .iter()
        .map(|(old, new)| ((*old).to_owned(), (*new).to_owned()))
        .collect()
}

#[test]
fn is_in_and_replace_render_as_python() {
    let label = CellExpr::column("leiden");
    let inside = label.is_in(text(&["1", "it's"])).unwrap();
    assert_eq!(inside.dtype(), ExprDtype::Boolean);
    assert_eq!(
        inside.to_string(),
        "cell_column('leiden').is_in(['1', 'it\\'s'])"
    );
    let sum = CellExpr::binary(n_features(), BinaryOp::Add, Literal::Int(1)).unwrap();
    assert_eq!(
        sum.is_in([Literal::Int(1), Literal::Float(2.5)])
            .unwrap()
            .to_string(),
        "(cell_column('n_features') + 1).is_in([1, 2.5])"
    );
    let renamed = label.replace(pairs(&[("0", "T"), ("1", "B")])).unwrap();
    assert_eq!(renamed.dtype(), ExprDtype::String);
    assert_eq!(
        renamed.to_string(),
        "cell_column('leiden').replace({'0': 'T', '1': 'B'})"
    );
}

#[test]
fn is_in_and_replace_check_their_operands() {
    let flag = gt(&n_features(), 1);
    for error in [
        flag.is_in(text(&["1"])).unwrap_err(),
        n_features()
            .is_in([Literal::Int(1), Literal::String("1".to_owned())])
            .unwrap_err(),
        flag.replace(pairs(&[])).unwrap_err(),
    ] {
        assert_eq!(error.code(), "CP-E205");
    }
}

#[test]
fn is_in_and_replace_evaluate_with_nulls() {
    let frame = DataFrame::new_infer_height(vec![
        Series::new("label".into(), &[Some("0"), None, Some("1"), Some("2")]).into(),
        Series::new("n".into(), &[Some(1_i64), None, Some(3), Some(4)]).into(),
    ])
    .unwrap();
    let label = CellExpr::column("label");
    let inside = label.is_in(text(&["0", "2", "9"])).unwrap();
    let numbers = CellExpr::column("n")
        .is_in([Literal::Int(3), Literal::Float(4.0), Literal::Int(9)])
        .unwrap();
    let swapped = label.replace(pairs(&[("0", "1"), ("1", "0")])).unwrap();
    let out = frame
        .lazy()
        .select([
            inside.to_polars().unwrap().alias("inside"),
            numbers.to_polars().unwrap().alias("numbers"),
            swapped.to_polars().unwrap().alias("swapped"),
        ])
        .collect()
        .unwrap();
    let booleans = |name: &str| -> Vec<Option<bool>> {
        out.column(name).unwrap().bool().unwrap().iter().collect()
    };
    assert_eq!(
        booleans("inside"),
        [Some(true), None, Some(false), Some(true)]
    );
    assert_eq!(
        booleans("numbers"),
        [Some(false), None, Some(true), Some(true)]
    );
    let names: Vec<Option<&str>> = out
        .column("swapped")
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .collect();
    assert_eq!(names, [Some("1"), None, Some("0"), Some("2")]);
}
