//! Task 12.9: `read_table_column` reads one column of a table (metadata, R1), as
//! stored, with the store's dtype and row checks.
#![allow(clippy::unwrap_used)]

use std::path::Path;

use cytoplex_store::{TableAxis, Tiling, read_table_column, write_table};
use polars::prelude::{DataFrame, DataType, IntoColumn, NamedFrom, ParquetWriter, Series};

const TILING: Tiling = Tiling {
    cell_block_size: 2,
    gene_block_size: 2,
};

fn cells() -> DataFrame {
    DataFrame::new_infer_height(vec![
        Series::new("cell_id".into(), &["C1", "C2", "C3"]).into_column(),
        Series::new("leiden".into(), &[Some("1"), None, Some("0")]).into_column(),
        Series::new("n_genes".into(), &[5_u32, 7, 9]).into_column(),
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

    let n_genes = read_table_column(store.path(), TableAxis::Cells, "n_genes", 3).unwrap();
    assert_eq!(n_genes.dtype(), &DataType::UInt32);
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
