//! 10x Genomics `.h5` input (Cell Ranger feature-barcode matrices, task 2.6).
//!
//! Does: read the v3 layout (Cell Ranger >= 3: group `matrix` with `barcodes`,
//! `features/{id,name,feature_type,genome,...}` and a features x cells CSC matrix) and
//! the v2 layout (one group per genome with `barcodes`, `genes`, `gene_names`). The
//! matrix is stored by cell, so it streams one cell block at a time. Counts are
//! integers and become a `uint32` layer. Extra feature columns keep their own type; the
//! `gene_id` column of a probe matrix (`raw_probe_bc_matrix.h5`), whose features are
//! probes, becomes `probe_gene_id` (issue 15, deviations.md), and its
//! `filtered_barcodes` becomes a Boolean cell column (issue 67).
//! Does not: filter features. `scanpy.read_10x_h5` keeps only "Gene Expression"
//! features by default (`gex_only=True`) and indexes features by symbol; cytoplex keeps
//! every feature, with the feature ID as `feature_id` and the symbol in `symbol`
//! (deviations.md). v2 files with several genomes are refused (pick one with
//! scanpy or h5py first).

use cytoplex_error::CytoplexError;
use hdf5_metno::types::TypeDescriptor;
use polars::prelude::{Column, DataFrame, DataType, IntoColumn, NamedFrom, Series};

use crate::import_convert::{Import, ImportLayer};
use crate::import_h5::{
    H5File, descriptor, length_1d, matrix_dtype, numeric_series, read_all, read_strings,
};
use crate::import_h5_matrix::{CsrRows, SparseParts};

/// Feature datasets that are not per-feature columns.
const SKIPPED_FEATURES: [&str; 3] = ["id", "name", "_all_tag_keys"];

/// The feature-table column of a file's own `gene_id` (decided by the user, issue 15).
const PROBE_GENE_ID: &str = "probe_gene_id";

/// The per-barcode dataset of a probe matrix, and the cell column made from it: whether
/// Cell Ranger called the barcode a cell.
const FILTERED_BARCODES: &str = "filtered_barcodes";

/// Read a 10x `.h5` file; `layer` names its count matrix.
pub(crate) fn read_10x<'a>(file: &'a H5File, layer: &str) -> Result<Import<'a>, CytoplexError> {
    let accepted = "pass a 10x .h5 file from Cell Ranger (v2: one group per genome; v3: a group 'matrix' with 'features')";
    let (group, feature_columns) = if file.exists("matrix/features") {
        let mut columns = vec![
            ("feature_id".to_owned(), "matrix/features/id".to_owned()),
            ("symbol".to_owned(), "matrix/features/name".to_owned()),
        ];
        let features = file.group("matrix/features", accepted)?;
        let names = features
            .member_names()
            .map_err(|error| file.read_error("matrix/features", error))?;
        for name in names {
            if SKIPPED_FEATURES.contains(&name.as_str()) {
                continue;
            }
            let member = format!("matrix/features/{name}");
            if file.file.dataset(&member).is_ok() {
                // `id` is our `feature_id`: in a probe matrix it is the probe, the unique
                // key, and the file's `gene_id` is the gene several probes share.
                let name = match name.as_str() {
                    "gene_id" => PROBE_GENE_ID.to_owned(),
                    _ => name,
                };
                columns.push((name, member));
            }
        }
        check_names(file, &columns)?;
        ("matrix".to_owned(), columns)
    } else {
        let names = file
            .file
            .member_names()
            .map_err(|error| file.read_error("/", error))?;
        let genomes: Vec<&String> = names
            .iter()
            .filter(|name| file.file.group(name).is_ok())
            .collect();
        let genome = match genomes.as_slice() {
            [genome] => (*genome).clone(),
            [] => return Err(file.unsupported("/", "it has no matrix group", accepted)),
            several => {
                return Err(file.unsupported(
                    "/",
                    &format!("it holds {} genomes ({}); cytoplex imports one", several.len(), names.join(", ")),
                    "write one genome to its own .h5 file (or an .h5ad with scanpy.read_10x_h5(genome=...)), then convert that",
                ));
            }
        };
        let columns = vec![
            ("feature_id".to_owned(), format!("{genome}/genes")),
            ("symbol".to_owned(), format!("{genome}/gene_names")),
        ];
        (genome, columns)
    };

    let shape_member = format!("{group}/shape");
    let shape_dataset = file.dataset(&shape_member, accepted)?;
    let shape = read_all::<u64>(file, &shape_member, &shape_dataset)?;
    let [n_features, n_cells] = shape[..] else {
        return Err(file.unsupported(
            &shape_member,
            &format!("shape has {} entries, not 2", shape.len()),
            accepted,
        ));
    };

    let barcodes_member = format!("{group}/barcodes");
    let barcodes_dataset = file.dataset(&barcodes_member, accepted)?;
    let barcodes = read_strings(file, &barcodes_member, &barcodes_dataset)?;
    check_length(
        file,
        &barcodes_member,
        barcodes.len() as u64,
        n_cells,
        "cells",
    )?;
    let n_barcodes = barcodes.len();
    let mut cell_columns = vec![Series::new("cell_id".into(), barcodes).into_column()];
    let filtered_member = format!("{group}/{FILTERED_BARCODES}");
    if file.exists(&filtered_member) {
        let dataset = file.dataset(&filtered_member, accepted)?;
        let length = length_1d(file, &filtered_member, &dataset)?;
        check_length(file, &filtered_member, length, n_cells, "cells")?;
        // scanpy reads it as booleans whatever numbers the file stores.
        let filtered = numeric_series(file, &filtered_member, FILTERED_BARCODES, &dataset, None)?
            .cast(&DataType::Boolean)
            .map_err(|error| file.read_error(&filtered_member, error))?;
        cell_columns.push(filtered.into_column());
    }
    let cells = DataFrame::new(n_barcodes, cell_columns)
        .map_err(|error| file.read_error(&barcodes_member, error))?;

    let mut columns: Vec<Column> = Vec::with_capacity(feature_columns.len());
    for (name, member) in feature_columns {
        let dataset = file.dataset(&member, accepted)?;
        let length = length_1d(file, &member, &dataset)?;
        check_length(file, &member, length, n_features, "features")?;
        // Only extra columns may hold numbers or booleans; IDs and symbols are strings.
        let text = columns.len() < 2
            || matches!(
                descriptor(file, &member, &dataset)?,
                TypeDescriptor::VarLenUnicode
                    | TypeDescriptor::VarLenAscii
                    | TypeDescriptor::FixedAscii(_)
                    | TypeDescriptor::FixedUnicode(_)
            );
        let series = if text {
            Series::new(name.as_str().into(), read_strings(file, &member, &dataset)?)
        } else {
            numeric_series(file, &member, &name, &dataset, None)?
        };
        columns.push(series.into_column());
    }
    let features = DataFrame::new(n_features as usize, columns)
        .map_err(|error| file.read_error(&group, error))?;

    let data_member = format!("{group}/data");
    let data = file.dataset(&data_member, accepted)?;
    let dtype = matrix_dtype(file, &data_member, &data)?;
    let parts = SparseParts::open(file, &group, n_cells, n_features)?;
    Ok(Import {
        kind: "10x_h5",
        cells,
        features,
        ordered: Vec::new(),
        layers: vec![ImportLayer {
            name: layer.to_owned(),
            source: Box::new(CsrRows::new(file, parts, dtype)),
        }],
        default_layer: None,
    })
}

/// `CP-E120` if a feature column of the file takes a feature-table name that another one
/// already has: `symbol` (made from `name`) or `probe_gene_id` (made from `gene_id`).
fn check_names(file: &H5File, columns: &[(String, String)]) -> Result<(), CytoplexError> {
    for (position, (name, member)) in columns.iter().enumerate() {
        let Some((_, other)) = columns[..position].iter().find(|(used, _)| used == name) else {
            continue;
        };
        // Name the file's column of that name, not the one cytoplex renames.
        let (clashing, source) = if member.ends_with(&format!("/{name}")) {
            (member, other)
        } else {
            (other, member)
        };
        return Err(file.unsupported(
            clashing,
            &format!("the feature table already has a column '{name}', made from {source}"),
            "rename this dataset in the file (h5py: file.move(old, new)), then convert again",
        ));
    }
    Ok(())
}

/// `CP-E121` unless `member` has `expected` entries (the matrix shape).
fn check_length(
    file: &H5File,
    member: &str,
    found: u64,
    expected: u64,
    what: &str,
) -> Result<(), CytoplexError> {
    if found == expected {
        return Ok(());
    }
    Err(CytoplexError::InvalidInput {
        path: file.label(member),
        location: "the whole dataset".to_owned(),
        problem: format!("it has {found} entries, but the matrix shape has {expected} {what}"),
        advice: "re-export the matrix with Cell Ranger".to_owned(),
    })
}
