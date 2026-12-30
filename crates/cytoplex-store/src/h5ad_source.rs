//! An `.h5ad` file or AnnData Zarr folder (issue 76) in the place of a store (task 2.10).
//!
//! Does: tell such a path from a store's ([`is_anndata`]), and give what a plan reads
//! besides the matrices: the schema `convert` would write for the file
//! ([`h5ad_schema`]) and its cell and feature tables as the store would hold them
//! ([`h5ad_table`]: checked, strings as `Enum`, repeated IDs handled as asked).
//! It also reads an embedding or graph ([`h5ad_embedding`], [`h5ad_graph`]) and names the
//! members a scan leaves out ([`h5ad_left_out`]), as `convert` does (issue 57).
//! Does not: read matrix values (see `h5ad_layer`), write anything, or read `varp` or, but for the
//! tissue images ([`h5ad_images`]), `uns` (`convert` does not either).
//!
//! The layer sizes (`nnz`) are the entries the file stores: an upper bound where it
//! holds zeros or repeated entries, and cells x features for a dense matrix. The exact
//! count would need a pass over the values (decided by the user, Dec 14, 2026).

use std::path::Path;

use cytoplex_core::{
    AtlasSchema, ColumnDtype, H5adScan, LayerSchema, OnDuplicateIds, SYMBOL_COLUMN,
};
use cytoplex_error::CytoplexError;
use polars::prelude::DataFrame;

use crate::embedding_io::Embedding;
use crate::graph_io::Graph;
use crate::image_io::{ImageLibrary, checked_libraries};
use crate::import_file::{InputFile, attr_string};
use crate::import_h5ad::{
    IdSource, RAW_MATRIX, has_x, read_dataframe, read_h5ad, table_rows, x_layer_name,
};
use crate::import_ids::suffix_ids;
use crate::import_images::plan_images;
use crate::import_members::{ImportMember, MemberPlan, StoredMember, plan_members};
use crate::import_symbols::add_symbols;
use crate::import_zarr::is_anndata_zarr;
use crate::names::validate_member_name;
use crate::store_json::{StoreMembers, atlas_schema};
use crate::store_storage::starts_as_zip;
use crate::table_axis::TableAxis;
use crate::table_check::{PlainStrings, check_table};
use crate::table_columns::table_columns;
use crate::table_io::encode_strings;
use crate::tiling::{TileGrid, Tiling};

/// Whether `path` is an AnnData rather than a store: a file named `.h5ad` that is not a zip,
/// or a Zarr folder whose root says so, whatever its name.
pub fn is_anndata(path: &Path) -> bool {
    if path.is_dir() {
        return is_anndata_zarr(path);
    }
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("h5ad"))
        && !starts_as_zip(path)
}

/// The schema of the store `convert` would write for the file at `path` with the same
/// `options`.
///
/// # Errors
/// What `convert` raises before it reads a matrix (`CP-E101` for repeated IDs,
/// `CP-E103` for a layer name used twice, `CP-E110`, `CP-E112`, `CP-E120`, ...), and
/// then `CP-E120` for a `csc_matrix`.
pub(crate) fn h5ad_schema(path: &Path, options: &H5adScan) -> Result<AtlasSchema, CytoplexError> {
    let file = InputFile::open(path)?;
    let members = h5ad_layers(&file, options)?;
    // The importer's reading and checks. No matrix is read: no budget, one row.
    let import = read_h5ad(
        &file,
        Some(&options.layer),
        options.raw_layer.as_deref(),
        IdSource::ColumnOrIndex,
        1,
        1,
    )?;
    let (n_cells, n_features) = (
        import.cells.height() as u64,
        import.features.height() as u64,
    );
    let describe = |axis: TableAxis, frame: DataFrame| {
        let mut columns = table_columns(axis, &prepared(axis, frame, options)?)?;
        for column in &mut columns {
            if let ColumnDtype::Enum { ordered, .. } = &mut column.dtype {
                *ordered = import
                    .ordered
                    .iter()
                    .any(|(of, name)| *of == axis && *name == column.name);
            }
        }
        Ok::<_, CytoplexError>(columns)
    };
    let cells = describe(TableAxis::Cells, import.cells)?;
    let features = describe(TableAxis::Features, import.features)?;
    let tiling = Tiling::default();
    TileGrid::new(n_cells, n_features, tiling)?;
    let mut layers: Vec<LayerSchema> = Vec::new();
    for (layer, (_, member)) in import.layers.iter().zip(&members) {
        validate_member_name("layer", &layer.name)?;
        if let Some(earlier) = layers
            .iter()
            .find(|earlier| earlier.name.eq_ignore_ascii_case(&layer.name))
        {
            return Err(CytoplexError::MemberExists {
                kind: "layer".to_owned(),
                name: layer.name.clone(),
                existing: earlier.name.clone(),
            });
        }
        let nnz = match file.find_group(member)? {
            None => n_cells.saturating_mul(n_features),
            Some(_) => file
                .array(&format!("{member}/data"), "store the matrix as csr_matrix")?
                .size(),
        };
        layers.push(LayerSchema {
            name: layer.name.clone(),
            dtype: layer.source.dtype().into(),
            nnz,
        });
    }
    // Last: what `convert` refuses too would still be wrong after converting.
    for (_, member) in &members {
        refuse_csc(&file, member)?;
    }
    let images = checked_libraries(&import.images)?
        .into_iter()
        .map(|(_, entry)| entry)
        .collect();
    Ok(atlas_schema(
        n_cells,
        n_features,
        tiling,
        cells,
        features,
        StoreMembers {
            layers,
            default_layer: import.default_layer,
            embeddings: import
                .members
                .iter()
                .filter_map(ImportMember::embedding_schema)
                .collect(),
            graphs: import
                .members
                .iter()
                .filter_map(ImportMember::graph_schema)
                .collect(),
            images,
            modalities: Vec::new(),
        },
    ))
}

/// The `axis` table of the file at `path`, as its store's would be read: every column,
/// or the ID column and those named in `only`.
///
/// # Errors
/// As [`h5ad_schema`], for this table.
pub(crate) fn h5ad_table(
    path: &Path,
    axis: TableAxis,
    only: Option<&[&str]>,
    options: &H5adScan,
) -> Result<DataFrame, CytoplexError> {
    let member = match axis {
        TableAxis::Cells => "obs",
        TableAxis::Features => "var",
    };
    // The `symbol` column of `options.symbol` is read from the column it copies.
    let mut names = only.map(<[&str]>::to_vec);
    let mut prepare = options.clone();
    if let (Some(names), Some(from)) = (&mut names, options.symbol.as_deref()) {
        match names.iter().position(|name| *name == SYMBOL_COLUMN) {
            Some(position) if axis == TableAxis::Features => names[position] = from,
            _ => prepare.symbol = None,
        }
    }
    let only = names.as_deref();
    let frame = read_dataframe(
        &InputFile::open(path)?,
        member,
        axis,
        IdSource::ColumnOrIndex,
        only,
        &mut Vec::new(),
    )?;
    prepared(axis, frame, &prepare)
}

/// `frame` checked and encoded as `convert` writes it.
fn prepared(
    axis: TableAxis,
    mut frame: DataFrame,
    options: &H5adScan,
) -> Result<DataFrame, CytoplexError> {
    if options.on_duplicate_ids == OnDuplicateIds::Suffix {
        suffix_ids(&mut frame, axis)?;
    }
    if axis == TableAxis::Features {
        add_symbols(&mut frame, options.symbol.as_deref())?;
    }
    check_table(axis, &frame, PlainStrings::Allowed)?;
    encode_strings(axis, &frame)
}

/// The layer name of `X` in the AnnData at `path` when the caller gives none: the one a
/// cytoplex export recorded, else the importer's default (issue 80).
pub(crate) fn h5ad_x_layer(path: &Path) -> Result<String, CytoplexError> {
    Ok(x_layer_name(&InputFile::open(path)?, None))
}

/// The members of the file at `path` that `convert` would import as embeddings and graphs.
fn members(file: &InputFile) -> Result<MemberPlan<'_>, CytoplexError> {
    plan_members(file, table_rows(file, "obs")?, table_rows(file, "var")?)
}

/// The tissue images of the file at `path`, none of them read.
///
/// # Errors
/// `CP-E110` if the file cannot be read.
pub(crate) fn h5ad_images(path: &Path) -> Result<Vec<ImageLibrary>, CytoplexError> {
    Ok(plan_images(&InputFile::open(path)?)?.libraries)
}

/// The members of `obsm`, `varm`, `obsp`, `varp` and `uns/spatial` that are not read, and why.
///
/// # Errors
/// `CP-E110`, `CP-E120` or `CP-E121` if the file cannot be read.
pub(crate) fn h5ad_left_out(path: &Path) -> Result<Vec<String>, CytoplexError> {
    let file = InputFile::open(path)?;
    let mut left_out = members(&file)?.left_out;
    left_out.extend(plan_images(&file)?.left_out);
    Ok(left_out)
}

/// The embedding `name` of the AnnData at `path`, whole.
///
/// # Errors
/// `CP-E109` if there is none; `CP-E110`, `CP-E120` or `CP-E121` if it cannot be read.
pub(crate) fn h5ad_embedding(path: &Path, name: &str) -> Result<Embedding, CytoplexError> {
    match h5ad_stored(path, name, false)? {
        Some(StoredMember::Embedding(embedding)) => Ok(embedding),
        _ => Err(missing(path, "embedding", name)),
    }
}

/// The graph `name` of the AnnData at `path`, whole.
///
/// # Errors
/// As [`h5ad_embedding`].
pub(crate) fn h5ad_graph(path: &Path, name: &str) -> Result<Graph, CytoplexError> {
    match h5ad_stored(path, name, true)? {
        Some(StoredMember::Graph(graph)) => Ok(graph),
        _ => Err(missing(path, "graph", name)),
    }
}

fn h5ad_stored(
    path: &Path,
    name: &str,
    graph: bool,
) -> Result<Option<StoredMember>, CytoplexError> {
    let file = InputFile::open(path)?;
    let found = members(&file)?
        .members
        .into_iter()
        .find(|member| member.is_graph() == graph && member.name() == name);
    found.map(|member| member.read()).transpose()
}

fn missing(path: &Path, kind: &str, name: &str) -> CytoplexError {
    CytoplexError::MissingMember {
        kind: kind.to_owned(),
        name: name.to_owned(),
        store: path.display().to_string(),
        suggestions: Box::default(),
    }
}

/// Every matrix of the file, in the importer's order: the layer's name (`layer` for
/// `X`, `raw_layer` for `raw/X`) and its member.
fn h5ad_layers(
    file: &InputFile,
    options: &H5adScan,
) -> Result<Vec<(String, String)>, CytoplexError> {
    let mut layers = Vec::new();
    if has_x(file)? {
        layers.push((options.layer.clone(), "X".to_owned()));
    }
    if file.exists("layers") {
        file.group("layers", "store layers as a dict group")?;
        let names = file.member_names("layers")?;
        layers.extend(names.into_iter().map(|name| {
            let member = format!("layers/{name}");
            (name, member)
        }));
    }
    if let Some(name) = &options.raw_layer {
        layers.push((name.clone(), RAW_MATRIX.to_owned()));
    }
    Ok(layers)
}

/// The member that holds layer `layer`.
///
/// # Errors
/// `CP-E109` if there is none.
pub(crate) fn h5ad_member(
    file: &InputFile,
    layer: &str,
    options: &H5adScan,
) -> Result<String, CytoplexError> {
    h5ad_layers(file, options)?
        .into_iter()
        .find(|(name, _)| name == layer)
        .map(|(_, member)| member)
        .ok_or_else(|| CytoplexError::MissingMember {
            kind: "layer".to_owned(),
            name: layer.to_owned(),
            store: file.path.clone(),
            suggestions: Box::default(),
        })
}

/// `CP-E120` if `member` is a `csc_matrix`.
pub(crate) fn refuse_csc(file: &InputFile, member: &str) -> Result<(), CytoplexError> {
    let kind = file
        .find_group(member)?
        .and_then(|group| attr_string(&group, "encoding-type"));
    if kind.as_deref() == Some("csc_matrix") {
        return Err(file.unsupported(
            member,
            "it is stored by feature (csc_matrix), so reading one block of cells would read the whole matrix",
            "convert the file once with cytoplex.convert and scan the store, or save the matrix as csr_matrix",
        ));
    }
    Ok(())
}
