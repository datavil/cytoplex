//! Write and read a cell or feature table as Parquet with Polars (format.md §5).
//!
//! Does: [`write_table`] checks a table, turns every non-ID `String` column into an
//! `Enum` and writes `cells.parquet` or `features.parquet` with the settings of §5.7;
//! [`read_table`] reads one back and checks it, [`read_table_columns`] only some of its
//! columns, [`read_table_layout`] only its schema; [`read_ids`] and [`read_symbols`] read
//! only the ID column or the feature `symbol` column (metadata for plan build, tasks 3.5
//! and 3.9).
//! Does not: check the row count against the matrix, write `schema.json` or write
//! atomically (see `store_writer`, task 2.5), or import anndata tables (task 2.6). A
//! failed write can leave a partial file behind.

use std::collections::{BTreeSet, HashSet};
use std::io::Cursor;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use polars::prelude::{
    Column, DataFrame, DataType, FrozenCategories, ParallelStrategy, ParquetCompression,
    ParquetReader, ParquetWriter, PolarsError, PolarsResult, SerReader, StatisticsOptions,
};

use crate::old_names::StoreNames;
use crate::store_storage::{MappedFile, StoreStorage};
use crate::table_axis::TableAxis;
use crate::table_check::{PlainStrings, check_column, check_id_column, check_table};
use crate::table_columns::{ColumnSchema, table_columns};
use crate::tiling::Tiling;
use crate::zarr_arrays::store_io;

/// Write `frame` as the `axis` table of the store at `store` (format.md §5).
///
/// The first column must be the String ID column (`cell_id` or `feature_id`). Every other
/// `String` column is stored as an `Enum` whose categories are its distinct non-null
/// values in byte order (format.md §5.4), as anndata sorts the categories of string
/// columns. `Enum` columns keep their categories, used or not, in order. Row groups
/// hold one cell block (cells) or one feature block (features) of `tiling` (format.md
/// §5.7).
///
/// # Errors
/// - `CP-E112` for a missing or misplaced ID column, or a bad column name or dtype.
/// - `CP-E111` for null or empty IDs.
/// - `CP-E101` for duplicate IDs.
/// - `CP-E104` if the row group size from `tiling` is 0.
/// - `CP-E103` if the table file already exists.
/// - `CP-E110` if the file system or the Parquet writer fails.
pub fn write_table(
    store: &Path,
    axis: TableAxis,
    frame: &DataFrame,
    tiling: Tiling,
) -> Result<(), CytoplexError> {
    write_table_columns(&StoreStorage::open(store)?, store, axis, frame, tiling).map(|_| ())
}

/// [`write_table`] into `storage`, which `store` names in errors, returning the stored columns as `schema.json` lists them (format.md
/// §8): string columns as they were stored, as `Enum`.
pub(crate) fn write_table_columns(
    storage: &StoreStorage,
    store: &Path,
    axis: TableAxis,
    frame: &DataFrame,
    tiling: Tiling,
) -> Result<Vec<ColumnSchema>, CytoplexError> {
    check_table(axis, frame, PlainStrings::Allowed)?;
    let row_group_size = match axis.row_group_size(tiling) {
        0 => {
            return Err(CytoplexError::InvalidParameter {
                parameter: match axis {
                    TableAxis::Cells => "cell_block_size",
                    TableAxis::Features => "feature_block_size",
                }
                .to_owned(),
                value: "0".to_owned(),
                accepted: "a positive number of rows".to_owned(),
            });
        }
        // Larger than any table: one row group.
        size => usize::try_from(size).unwrap_or(usize::MAX),
    };
    let mut stored = encode_strings(axis, frame)?;

    let path = store.join(axis.file_name());
    let path_text = path.display().to_string();
    let mut file = match storage.create(axis.file_name()) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            return Err(CytoplexError::MemberExists {
                kind: "table".to_owned(),
                name: axis.as_str().to_owned(),
                existing: axis.file_name().to_owned(),
            });
        }
        Err(error) => return Err(store_io("create table", &path_text, error)),
    };
    let write_error =
        |error: polars::prelude::PolarsError| store_io("write table", &path_text, error);
    // One `write_batch` per block of rows, each a single chunk: one row group each
    // (`ParquetWriter::finish` would merge a short last group into the one before).
    stored.rechunk_mut();
    let mut writer = ParquetWriter::new(&mut file)
        // No level: Polars' default zstd level, 3, the layers' default too. (Polars does
        // not export its level type; a pinned Polars version keeps the bytes fixed.)
        .with_compression(ParquetCompression::Zstd(None))
        .with_statistics(StatisticsOptions::default())
        .batched(stored.schema())
        .map_err(write_error)?;
    let mut offset = 0;
    while offset < stored.height() {
        let block = stored.slice(offset as i64, row_group_size);
        let block = own_categories(block).map_err(write_error)?;
        writer.write_batch(&block).map_err(write_error)?;
        offset += block.height();
    }
    writer.finish().map_err(write_error)?;
    file.finish()
        .map_err(|error| store_io("write table", &path_text, error))?;
    table_columns(axis, &stored)
}

/// `block`, a row group about to be written, with each `Enum` of more categories than the
/// block has rows cast to an `Enum` of the categories the block uses.
///
/// Polars writes all categories of an `Enum` into the dictionary of every row group, so a
/// text column with a value per row made a file, and the time to read it, grow with the
/// square of the rows (issue 33). The column's own categories, in their order, are in the
/// file's schema, which readers map each row group's dictionary to (format.md §5.4).
fn own_categories(mut block: DataFrame) -> PolarsResult<DataFrame> {
    let wide: Vec<Column> = block
        .columns()
        .iter()
        .filter(|column| {
            matches!(column.dtype(), DataType::Enum(categories, _)
                if categories.categories().len() > block.height())
        })
        .cloned()
        .collect();
    for column in wide {
        block.with_column(string_to_enum(&column.cast(&DataType::String)?)?)?;
    }
    Ok(block)
}

/// A Parquet reader of a table that decodes columns in parallel, never row groups.
///
/// Polars' default strategy decodes the row groups of a table with more row groups
/// than columns in parallel, and each row group of an `Enum` column builds a lookup
/// of all its categories: pbmc3k's `symbol` (32 738 categories, 32 row groups) peaked
/// at about 50 MB to hold 5 MB. By columns it peaks at about 1.5 times what it holds
/// (task 5.10).
fn table_reader(file: &MappedFile) -> ParquetReader<Cursor<MappedFile>> {
    ParquetReader::new(file.reader()).read_parallel(ParallelStrategy::Columns)
}

/// `read`, with a panic as an error: Polars' Parquet reader panics on some damaged files
/// (`thrift bool field` for a changed byte of the footer, issue 77).
fn no_panic<T>(read: impl FnOnce() -> PolarsResult<T>) -> PolarsResult<T> {
    // Nothing `read` touched is used after a panic: every reader is its own.
    catch_unwind(AssertUnwindSafe(read)).unwrap_or_else(|panic| {
        let problem = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("the Parquet reader panicked");
        Err(PolarsError::ComputeError(
            format!("the file is damaged: {problem}").into(),
        ))
    })
}

/// The frame `read` decodes, checked to have as many values in each column as rows: from a
/// footer with a changed row count Polars builds a frame it panics on later.
fn decode(read: impl FnOnce() -> PolarsResult<DataFrame>) -> PolarsResult<DataFrame> {
    let frame = no_panic(read)?;
    match frame
        .columns()
        .iter()
        .find(|column| column.len() != frame.height())
    {
        None => Ok(frame),
        Some(column) => Err(PolarsError::ShapeMismatch(
            format!(
                "the file is damaged: the column '{}' has {} values, but the table {} rows",
                column.name(),
                column.len(),
                frame.height()
            )
            .into(),
        )),
    }
}

/// The columns `names` (all for `None`) of the table `file`, in table order, as stored.
///
/// For an `Enum`, Polars builds a lookup of all categories for every row group, which a
/// text column with a value per row makes quadratic (issue 33). An `Enum` of more
/// categories than a row group has rows is therefore read as text, and cast once.
fn read_frame(file: &MappedFile, names: Option<Vec<String>>) -> PolarsResult<DataFrame> {
    let mut reader = table_reader(file).with_columns(names.clone());
    let metadata = reader.get_metadata()?.clone();
    let layout = table_reader(file)
        .with_columns(names)
        .with_slice(Some((0, 0)))
        .finish()?;
    let group_rows = metadata.row_groups.iter().map(|group| group.num_rows());
    let group_rows = group_rows.max().unwrap_or(0);
    let is_wide = |column: &Column| {
        matches!(column.dtype(), DataType::Enum(categories, _)
            if categories.categories().len() > group_rows)
    };
    let (wide, narrow): (Vec<&Column>, Vec<&Column>) =
        layout.columns().iter().partition(|column| is_wide(column));
    if wide.is_empty() || metadata.row_groups.len() < 2 {
        return reader.finish();
    }
    let names_of = |columns: &[&Column]| -> Vec<String> {
        columns
            .iter()
            .map(|column| column.name().to_string())
            .collect()
    };
    // Without the Arrow schema in the footer, a dictionary of text is a text column.
    let mut plain = metadata.as_ref().clone();
    plain.key_value_metadata = None;
    let mut text = table_reader(file).with_columns(Some(names_of(&wide)));
    text.set_metadata(Arc::new(plain));
    let text = text.finish()?;
    let stored = match narrow.is_empty() {
        true => DataFrame::empty_with_height(text.height()),
        false => reader.with_columns(Some(names_of(&narrow))).finish()?,
    };
    let columns = layout
        .columns()
        .iter()
        .map(|column| match is_wide(column) {
            true => text.column(column.name())?.strict_cast(column.dtype()),
            false => stored.column(column.name()).cloned(),
        })
        .collect::<PolarsResult<Vec<Column>>>()?;
    DataFrame::new(text.height(), columns)
}

/// `frame`, columns of a stored `axis` table, with today's names (format.md §11.2).
fn current_columns(
    mut frame: DataFrame,
    names: StoreNames,
    axis: TableAxis,
) -> PolarsResult<DataFrame> {
    if names == StoreNames::Genes {
        let current: Vec<String> = frame
            .get_column_names()
            .iter()
            .map(|name| names.swap_column(axis, name).to_owned())
            .collect();
        frame.set_column_names(&current)?;
    }
    Ok(frame)
}

/// Read the `axis` table of the store at `store` and check it (format.md §5).
///
/// Returns a new frame the caller owns: the String ID column first, string columns as
/// `Enum`.
///
/// # Errors
/// - `CP-E110` if the file cannot be opened or is not Parquet.
/// - `CP-E113` if the table breaks format.md §5.2, §5.3, §5.4 or §5.6.
pub fn read_table(store: &Path, axis: TableAxis) -> Result<DataFrame, CytoplexError> {
    read_checked(store, axis, None)
}

/// The rows `slice` (offset and length; all of them for `None`) of the `axis` table,
/// checked by [`check_table`].
fn read_checked(
    store: &Path,
    axis: TableAxis,
    slice: Option<(usize, usize)>,
) -> Result<DataFrame, CytoplexError> {
    let storage = StoreStorage::open(store)?;
    let names = StoreNames::of_storage(&storage);
    let path = store.join(names.table_file(axis));
    let path_text = path.display().to_string();
    let file = storage
        .map(names.table_file(axis))
        .map_err(|error| store_io("open table", &path_text, error))?;
    let frame = match slice {
        Some(_) => decode(|| table_reader(&file).with_slice(slice).finish()),
        None => decode(|| read_frame(&file, None)),
    }
    .and_then(|frame| current_columns(frame, names, axis))
    .map_err(|error| store_io("read table", &path_text, error))?;
    check_table(axis, &frame, PlainStrings::Forbidden).map_err(|error| {
        CytoplexError::CorruptTable {
            path: path_text.clone(),
            problem: problem_text(&error),
        }
    })?;
    Ok(frame)
}

/// Read the ID column of the `axis` table of the store at `store`, and only that column
/// (task 3.5: plans resolve feature names against it). `n_rows` is the axis length from
/// `schema.json`.
///
/// Returns the IDs in table order, a new vector the caller owns.
///
/// # Errors
/// - `CP-E110` if the file cannot be opened, is not Parquet or has no ID column.
/// - `CP-E113` if the ID column is not `String`, holds a null or a duplicate, or does
///   not have `n_rows` rows (format.md §5.1, §5.2).
pub fn read_ids(store: &Path, axis: TableAxis, n_rows: u64) -> Result<Vec<String>, CytoplexError> {
    read_ids_of(&StoreStorage::open(store)?, store, axis, n_rows)
}

/// [`read_ids`] of the open `storage`, which `store` names in errors.
pub(crate) fn read_ids_of(
    storage: &StoreStorage,
    store: &Path,
    axis: TableAxis,
    n_rows: u64,
) -> Result<Vec<String>, CytoplexError> {
    let names = StoreNames::of_storage(storage);
    let path = store.join(names.table_file(axis));
    let path_text = path.display().to_string();
    let corrupt = |problem: String| CytoplexError::CorruptTable {
        path: path_text.clone(),
        problem,
    };
    let file = storage
        .map(names.table_file(axis))
        .map_err(|error| store_io("open table", &path_text, error))?;
    let id_column = names.swap_column(axis, axis.id_column()).to_owned();
    let frame = decode(|| {
        table_reader(&file)
            .with_columns(Some(vec![id_column]))
            .finish()
    })
    .and_then(|frame| current_columns(frame, names, axis))
    .map_err(|error| store_io("read table", &path_text, error))?;
    let column = frame
        .column(axis.id_column())
        .map_err(|error| store_io("read table", &path_text, error))?;
    let ids = column.str().map_err(|_| {
        corrupt(format!(
            "the ID column '{}' is {}, not String",
            axis.id_column(),
            column.dtype()
        ))
    })?;
    if u64::try_from(ids.len()).ok() != Some(n_rows) {
        return Err(corrupt(format!(
            "it has {} rows, but schema.json says {n_rows}",
            ids.len()
        )));
    }
    let mut seen = HashSet::with_capacity(ids.len());
    ids.iter()
        .map(|id| {
            let id = id.ok_or_else(|| {
                corrupt(format!("the ID column '{}' holds a null", axis.id_column()))
            })?;
            if !seen.insert(id) {
                return Err(corrupt(format!(
                    "the ID column '{}' holds '{id}' more than once",
                    axis.id_column()
                )));
            }
            Ok(id.to_owned())
        })
        .collect()
}

/// Read the column `name` of the `axis` table of the store at `store`, and only that
/// column (task 12.9: `rank_genes_groups` needs one cell column, not the whole table).
/// `n_rows` is the axis length from `schema.json`.
///
/// Returns the column as stored (strings as `Enum`), a new column the caller owns.
///
/// # Errors
/// - `CP-E110` if the file cannot be opened, is not Parquet or has no column `name`.
/// - `CP-E113` if the column breaks format.md §5.2 or §5.4 (the ID column not `String`;
///   another column with a reserved name or a dtype a store does not allow, plain
///   `String` included) or does not have `n_rows` rows.
pub fn read_table_column(
    store: &Path,
    axis: TableAxis,
    name: &str,
    n_rows: u64,
) -> Result<Column, CytoplexError> {
    let storage = StoreStorage::open(store)?;
    let names = StoreNames::of_storage(&storage);
    let path = store.join(names.table_file(axis));
    let path_text = path.display().to_string();
    let corrupt = |problem: String| CytoplexError::CorruptTable {
        path: path_text.clone(),
        problem,
    };
    let file = storage
        .map(names.table_file(axis))
        .map_err(|error| store_io("open table", &path_text, error))?;
    let stored = names.swap_column(axis, name).to_owned();
    let mut frame = decode(|| read_frame(&file, Some(vec![stored])))
        .and_then(|frame| current_columns(frame, names, axis))
        .map_err(|error| store_io("read table", &path_text, error))?;
    let column = frame
        .drop_in_place(name)
        .map_err(|error| store_io("read table", &path_text, error))?;
    if name == axis.id_column() {
        if column.dtype() != &DataType::String {
            return Err(corrupt(format!(
                "the ID column '{name}' is {}, not String",
                column.dtype()
            )));
        }
    } else {
        check_column(&column, PlainStrings::Forbidden)
            .map_err(|(problem, _)| corrupt(format!("the column '{name}' {problem}")))?;
    }
    if u64::try_from(column.len()).ok() != Some(n_rows) {
        return Err(corrupt(format!(
            "it has {} rows, but schema.json says {n_rows}",
            column.len()
        )));
    }
    Ok(column)
}

/// Read the columns `names` of the `axis` table of the store at `store`, and only those
/// (issue 18: a run needs a few cell columns, and one text column with a value per cell
/// costs more to decode than all the others). `n_rows` is the axis length from
/// `schema.json`.
///
/// Returns a new frame of `n_rows` rows the caller owns: the columns in table order, as
/// stored (strings as `Enum`). A name the table does not have is left out, for the
/// caller to report where it is used. What the table's other columns hold is not
/// checked.
///
/// # Errors
/// - `CP-E110` if the file cannot be opened or is not Parquet.
/// - `CP-E113` if a column read breaks format.md §5.2 to §5.4 or §5.6 (the rules of
///   [`read_table`]), or the table does not have `n_rows` rows.
pub fn read_table_columns(
    store: &Path,
    axis: TableAxis,
    names: &[&str],
    n_rows: u64,
) -> Result<DataFrame, CytoplexError> {
    let storage = StoreStorage::open(store)?;
    let store_names = StoreNames::of_storage(&storage);
    let path = store.join(store_names.table_file(axis));
    let path_text = path.display().to_string();
    let corrupt = |problem: String| CytoplexError::CorruptTable {
        path: path_text.clone(),
        problem,
    };
    let read_error = |error: PolarsError| store_io("read table", &path_text, error);
    let file = storage
        .map(store_names.table_file(axis))
        .map_err(|error| store_io("open table", &path_text, error))?;
    let mut reader = table_reader(&file);
    let stored_rows = no_panic(|| reader.num_rows()).map_err(read_error)?;
    if u64::try_from(stored_rows).ok() != Some(n_rows) {
        return Err(corrupt(format!(
            "it has {stored_rows} rows, but schema.json says {n_rows}"
        )));
    }
    let columns: Vec<String> = no_panic(|| reader.schema())
        .map_err(read_error)?
        .iter_names()
        .filter(|name| names.contains(&store_names.swap_column(axis, name)))
        .map(ToString::to_string)
        .collect();
    if columns.is_empty() {
        return Ok(DataFrame::empty_with_height(stored_rows));
    }
    let frame = decode(|| read_frame(&file, Some(columns)))
        .and_then(|frame| current_columns(frame, store_names, axis))
        .map_err(read_error)?;
    for column in frame.columns() {
        if column.name() == axis.id_column() {
            check_id_column(axis, column).map_err(|error| corrupt(problem_text(&error)))?;
        } else {
            check_column(column, PlainStrings::Forbidden).map_err(|(problem, _)| {
                corrupt(format!("the column '{}' {problem}", column.name()))
            })?;
        }
    }
    Ok(frame)
}

/// The `axis` table of the store at `store` without its rows: the column names and
/// dtypes, an `Enum`'s categories included, from the file's footer alone (issue 18: a
/// lazy table gives its schema before it reads a column).
///
/// Returns a new frame of 0 rows the caller owns, the columns as [`read_table`] gives
/// them. The values are not checked.
///
/// # Errors
/// - `CP-E110` if the file cannot be opened or is not Parquet.
/// - `CP-E113` if a column's name, place or dtype breaks format.md §5.2 or §5.3.
pub fn read_table_layout(store: &Path, axis: TableAxis) -> Result<DataFrame, CytoplexError> {
    read_checked(store, axis, Some((0, 0)))
}

/// The message of `error` without its code, as the problem of a `CP-E113`.
fn problem_text(error: &CytoplexError) -> String {
    let message = error.to_string();
    let prefix = format!("{}: ", error.code());
    message.strip_prefix(&prefix).unwrap_or(&message).to_owned()
}

/// Read the `symbol` column of the feature table of the store at `store`, and only that
/// column (task 3.9: `by='symbol'` resolves a symbol to its feature ID at plan build).
/// `n_rows` is `n_features` from `schema.json`. Call it only when `schema.json` lists a
/// `symbol` column of dtype `Enum` (format.md §5.2: a string column, stored as `Enum`).
///
/// Returns one symbol per feature in table order, `None` where it is null, a new vector
/// the caller owns. Symbols need not be unique.
///
/// # Errors
/// - `CP-E110` if the file cannot be opened, is not Parquet or has no `symbol` column.
/// - `CP-E113` if the column is not `Enum` or does not have `n_rows` rows.
pub fn read_symbols(store: &Path, n_rows: u64) -> Result<Vec<Option<String>>, CytoplexError> {
    const SYMBOL: &str = "symbol";
    let storage = StoreStorage::open(store)?;
    let names = StoreNames::of_storage(&storage);
    let path = store.join(names.table_file(TableAxis::Features));
    let path_text = path.display().to_string();
    let corrupt = |problem: String| CytoplexError::CorruptTable {
        path: path_text.clone(),
        problem,
    };
    let file = storage
        .map(names.table_file(TableAxis::Features))
        .map_err(|error| store_io("open table", &path_text, error))?;
    let frame = decode(|| read_frame(&file, Some(vec![SYMBOL.to_owned()])))
        .map_err(|error| store_io("read table", &path_text, error))?;
    let column = frame
        .column(SYMBOL)
        .map_err(|error| store_io("read table", &path_text, error))?;
    if !matches!(column.dtype(), DataType::Enum(..)) {
        return Err(corrupt(format!(
            "the column '{SYMBOL}' is {}, not Enum",
            column.dtype()
        )));
    }
    if u64::try_from(column.len()).ok() != Some(n_rows) {
        return Err(corrupt(format!(
            "it has {} rows, but schema.json says {n_rows}",
            column.len()
        )));
    }
    let text = column
        .cast(&DataType::String)
        .map_err(|error| store_io("read table", &path_text, error))?;
    let symbols = text
        .str()
        .map_err(|error| store_io("read table", &path_text, error))?;
    Ok(symbols
        .iter()
        .map(|symbol| symbol.map(str::to_owned))
        .collect())
}

/// `frame` with every non-ID `String` column cast to an `Enum` of its sorted distinct
/// values.
pub(crate) fn encode_strings(
    axis: TableAxis,
    frame: &DataFrame,
) -> Result<DataFrame, CytoplexError> {
    let columns = frame
        .columns()
        .iter()
        .enumerate()
        .map(|(position, column)| {
            if position == 0 || column.dtype() != &DataType::String {
                return Ok(column.clone());
            }
            string_to_enum(column).map_err(|error| CytoplexError::InvalidTableColumn {
                axis: axis.as_str().to_owned(),
                column: column.name().to_string(),
                problem: format!("cannot be stored as an Enum: {error}"),
                accepted: "use at most 2^32 - 1 distinct values".to_owned(),
            })
        })
        .collect::<Result<Vec<Column>, CytoplexError>>()?;
    DataFrame::new(frame.height(), columns)
        .map_err(|error| store_io("build table", axis.file_name(), error))
}

fn string_to_enum(column: &Column) -> PolarsResult<Column> {
    let strings = column.str()?;
    let categories: BTreeSet<&str> = strings.iter().flatten().collect();
    let frozen = FrozenCategories::new(categories.iter().copied())?;
    column.strict_cast(&DataType::from_frozen_categories(frozen))
}
