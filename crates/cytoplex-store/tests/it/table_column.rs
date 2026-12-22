//! Task 12.9: `read_table_column` reads one column of a table (metadata, R1), as
//! stored, with the store's dtype and row checks. Issue 18: `read_table_columns` reads
//! some of them, checking only those.
#![allow(clippy::unwrap_used)]

use std::path::Path;

use cytoplex_store::{
    TableAxis, Tiling, read_table, read_table_column, read_table_columns, read_table_layout,
    write_table,
};
use polars::prelude::{DataFrame, DataType, IntoColumn, NamedFrom, ParquetWriter, Series};

const TILING: Tiling = Tiling {
    cell_block_size: 2,
    feature_block_size: 2,
};

fn cells() -> DataFrame {
    DataFrame::new_infer_height(vec![
        Series::new("cell_id".into(), &["C1", "C2", "C3"]).into_column(),
        Series::new("leiden".into(), &[Some("1"), None, Some("0")]).into_column(),
        Series::new("n_features".into(), &[5_u32, 7, 9]).into_column(),
    ])
    .unwrap()
}

fn write_foreign(store: &Path, mut frame: DataFrame) {
    let file = std::fs::File::create(store.join(TableAxis::Cells.file_name())).unwrap();
    ParquetWriter::new(file).finish(&mut frame).unwrap();
}

#[test]
fn one_column_is_read_as_stored() {
    let store = tempfile::tempdir().unwrap();
    write_table(store.path(), TableAxis::Cells, &cells(), TILING).unwrap();
    let leiden = read_table_column(store.path(), TableAxis::Cells, "leiden", 3).unwrap();
    assert!(matches!(leiden.dtype(), DataType::Enum(..)));
    let text = leiden.cast(&DataType::String).unwrap();
    let text: Vec<Option<&str>> = text.str().unwrap().iter().collect();
    assert_eq!(text, [Some("1"), None, Some("0")]);

    let n_features = read_table_column(store.path(), TableAxis::Cells, "n_features", 3).unwrap();
    assert_eq!(n_features.dtype(), &DataType::UInt32);
    let ids = read_table_column(store.path(), TableAxis::Cells, "cell_id", 3).unwrap();
    assert_eq!(ids.str().unwrap().get(2), Some("C3"));
}

#[test]
fn a_bad_column_is_ky_e113_or_e110() {
    let store = tempfile::tempdir().unwrap();
    write_table(store.path(), TableAxis::Cells, &cells(), TILING).unwrap();
    let error = read_table_column(store.path(), TableAxis::Cells, "leiden", 4).unwrap_err();
    assert_eq!(error.code(), "CP-E113");
    assert!(
        error
            .to_string()
            .contains("it has 3 rows, but schema.json says 4")
    );
    let error = read_table_column(store.path(), TableAxis::Cells, "missing", 3).unwrap_err();
    assert_eq!(error.code(), "CP-E110");

    // A plain String column breaks format.md §5.4 (strings are stored as Enum).
    let store = tempfile::tempdir().unwrap();
    write_foreign(store.path(), cells());
    let error = read_table_column(store.path(), TableAxis::Cells, "leiden", 3).unwrap_err();
    assert_eq!(error.code(), "CP-E113");
    assert!(error.to_string().contains("only the ID column may"));
}

#[test]
fn some_columns_are_read_in_table_order() {
    let store = tempfile::tempdir().unwrap();
    write_table(store.path(), TableAxis::Cells, &cells(), TILING).unwrap();
    let read = |names: &[&str]| read_table_columns(store.path(), TableAxis::Cells, names, 3);

    // A name the table does not have is left out, and a repeated one read once.
    let frame = read(&["n_features", "missing", "cell_id", "n_features"]).unwrap();
    assert_eq!(frame.get_column_names(), ["cell_id", "n_features"]);
    let whole = read_table(store.path(), TableAxis::Cells).unwrap();
    assert!(frame.equals(&whole.select(["cell_id", "n_features"]).unwrap()));
    assert_eq!(read(&["missing"]).unwrap().shape(), (3, 0));
}

#[test]
fn only_the_columns_read_are_checked() {
    let read = |store: &Path, names: &[&str], n_rows: u64| {
        read_table_columns(store, TableAxis::Cells, names, n_rows)
    };
    let store = tempfile::tempdir().unwrap();
    assert_eq!(
        read(store.path(), &["n_features"], 3).unwrap_err().code(),
        "CP-E110"
    );

    // A plain String column, and an ID twice.
    let mut frame = cells();
    frame
        .with_column(Series::new("cell_id".into(), &["C1", "C2", "C1"]).into_column())
        .unwrap();
    write_foreign(store.path(), frame);
    assert_eq!(read(store.path(), &["n_features"], 3).unwrap().width(), 1);
    for (names, n_rows, problem) in [
        (["leiden"], 3, "only the ID column may"),
        (["cell_id"], 3, "C1"),
        (["n_features"], 4, "it has 3 rows, but schema.json says 4"),
    ] {
        let error = read(store.path(), &names, n_rows).unwrap_err();
        assert_eq!(error.code(), "CP-E113", "{names:?}");
        assert!(error.to_string().contains(problem), "{error}");
    }
}

#[test]
fn the_layout_is_the_table_without_its_rows() {
    let store = tempfile::tempdir().unwrap();
    assert_eq!(
        read_table_layout(store.path(), TableAxis::Cells)
            .unwrap_err()
            .code(),
        "CP-E110"
    );
    write_table(store.path(), TableAxis::Cells, &cells(), TILING).unwrap();
    let layout = read_table_layout(store.path(), TableAxis::Cells).unwrap();
    let whole = read_table(store.path(), TableAxis::Cells).unwrap();
    assert_eq!(layout.height(), 0);
    // Enum dtypes are equal only with the same categories.
    assert_eq!(layout.schema(), whole.schema());

    // A plain String column breaks the format whatever its rows hold.
    write_foreign(store.path(), cells());
    let error = read_table_layout(store.path(), TableAxis::Cells).unwrap_err();
    assert_eq!(error.code(), "CP-E113");
}
