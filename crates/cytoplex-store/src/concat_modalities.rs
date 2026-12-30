//! `concat` of stores with several modalities (issue 63, format.md §2.2).
//!
//! Does: join the stores' joint cell tables, and each modality over all stores as
//! [`concat`](crate::concat()) joins stores with one matrix ([`Joined`]). The joint level decides the
//! cell IDs: with `on_duplicate_ids="suffix"` a cell gets its new ID there, and has the same one
//! in every modality. All tables are joined and checked before a matrix is read; then the
//! modalities are written one after another.
//! Does not: join stores with different modalities, or carry over embeddings and graphs, joint
//! or not (`concat` carries none).
//!
//! Memory: the tables of all modalities of all sources and the combined ones, and what `concat`
//! takes for the matrices of one modality.

use std::path::Path;

use cytoplex_core::ColumnDtype;
use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, NamedFrom, Series};

use crate::atlas_source::AtlasSource;
use crate::concat::{
    ConcatOptions, Joined, Source, finish_with_images, join_cells, read_store, string_ids,
};
use crate::concat_images::join_images;
use crate::modalities::match_rows;
use crate::store_writer::{StoreWriter, check_inputs};
use crate::table_axis::TableAxis;

/// A source with modalities.
pub(crate) struct JointSource {
    pub source: AtlasSource,
    /// Their names, in the store's order.
    pub modalities: Vec<String>,
}

/// Combine `stores`, labelled by `keys`, into a new store with their modalities at `target`, in
/// the first store's order.
///
/// # Errors
/// - `CP-E104` if two stores have different modalities.
/// - `CP-E122` if a modality has a cell its store's joint level lacks.
/// - Those of [`concat`](crate::concat()), for the joint cells or a modality, which is named.
pub(crate) fn concat_modalities(
    stores: &[JointSource],
    target: &Path,
    keys: &[String],
    options: &ConcatOptions,
) -> Result<(), CytoplexError> {
    let names = shared_modalities(stores)?;
    let mut joint = stores
        .iter()
        .map(|store| read_joint(&store.source))
        .collect::<Result<Vec<_>, CytoplexError>>()?;
    let images = join_images(&mut joint, keys, &options.label)?;
    // Every cell of a modality is in the joint level, so IDs unique here are unique in each.
    let (cells, ordered) = join_cells(&joint, keys, None, options)?;
    let new_ids = string_ids(&cells, TableAxis::Cells)?;
    let old_ids = joint
        .iter()
        .map(|source| string_ids(&source.cells, TableAxis::Cells))
        .collect::<Result<Vec<_>, CytoplexError>>()?;
    for source in &mut joint {
        source.cells = DataFrame::empty(); // Joined; only the images are still to come.
    }

    let tiling = options.convert.tiling;
    let mut modalities = Vec::with_capacity(names.len());
    for name in names {
        let mut sources = Vec::with_capacity(stores.len());
        let mut cell_ids = Vec::new();
        let mut start = 0;
        for (store, old_ids) in stores.iter().zip(&old_ids) {
            let source = read_store(&store.source.modality(name)?)?;
            let own = string_ids(&source.cells, TableAxis::Cells)?;
            let rows = match_rows(old_ids, &own, |cell| CytoplexError::CorruptSchema {
                store: store.source.path().display().to_string(),
                problem: format!(
                    "its modality '{name}' has cell '{cell}', which the root's cell table lacks"
                ),
            })?;
            cell_ids.extend(
                rows.iter()
                    .map(|row| new_ids[start + *row as usize].clone()),
            );
            start += old_ids.len();
            sources.push(source);
        }
        let joined = Joined::new(sources, keys, Some(cell_ids), options)
            .map_err(|error| in_modality(name, error))?;
        check_inputs(&joined.features, &joined.specs, tiling)
            .map_err(|error| in_modality(name, error))?;
        modalities.push((name, joined));
    }

    let mut root = StoreWriter::create_as(
        options.convert.layout,
        target,
        &no_features()?,
        &[],
        tiling,
        options.overwrite,
    )?;
    for (name, joined) in modalities {
        let block_size = tiling.feature_block_size;
        let writer = root.modality(name, &joined.features, &joined.specs, block_size)?;
        joined.write(writer)?;
    }
    for column in &ordered {
        root.mark_ordered(TableAxis::Cells, column);
    }
    finish_with_images(root, &cells, images, &joint)
}

/// The modalities every store has, in the first one's order.
///
/// # Errors
/// `CP-E104` if a store lacks one of the first store's or has another.
fn shared_modalities(stores: &[JointSource]) -> Result<&[String], CytoplexError> {
    let Some((first, rest)) = stores.split_first() else {
        return Ok(&[]);
    };
    let has_all = |names: &[String], wanted: &[String]| wanted.iter().all(|n| names.contains(n));
    for store in rest {
        if !has_all(&store.modalities, &first.modalities)
            || !has_all(&first.modalities, &store.modalities)
        {
            let list = |store: &JointSource| {
                format!(
                    "'{}' with modalities '{}'",
                    store.source.path().display(),
                    store.modalities.join("', '")
                )
            };
            return Err(CytoplexError::InvalidParameter {
                parameter: "sources".to_owned(),
                value: format!("{} and {}", list(first), list(store)),
                accepted: "stores with the same modalities, by the same names; give one other \
                           names with cytoplex.sink_modalities, or pass one modality of each by \
                           its path, such as 'cite.cpx/modalities/rna'"
                    .to_owned(),
            });
        }
    }
    Ok(&first.modalities)
}

/// The joint level of a store as a source of cells alone.
fn read_joint<'a>(source: &AtlasSource) -> Result<Source<'a>, CytoplexError> {
    let schema = source.schema()?;
    let ordered = (schema.cells.columns.iter())
        .filter(|column| matches!(column.dtype, ColumnDtype::Enum { ordered: true, .. }))
        .map(|column| (TableAxis::Cells, column.name.clone()))
        .collect();
    Ok(Source {
        cells: source.table(TableAxis::Cells)?,
        features: no_features()?,
        ordered,
        from_cells: Vec::new(),
        default_layer: None,
        layers: Vec::new(),
        images: source.image_libraries()?,
        images_from: Some(source.clone()),
        step: 1,
    })
}

/// The feature table of a joint level.
fn no_features() -> Result<DataFrame, CytoplexError> {
    let ids = Series::new(TableAxis::Features.id_column().into(), Vec::<String>::new());
    DataFrame::new(0, vec![ids.into()]).map_err(|error| CytoplexError::StoreIo {
        operation: "combine tables".to_owned(),
        path: "concat".to_owned(),
        detail: error.to_string(),
    })
}

/// `error` of joining the modality `name`, which it then names.
fn in_modality(name: &str, error: CytoplexError) -> CytoplexError {
    match error {
        CytoplexError::InvalidTableColumn {
            axis,
            column,
            problem,
            accepted,
        } => CytoplexError::InvalidTableColumn {
            axis,
            column,
            problem: format!("{problem} (modality '{name}')"),
            accepted,
        },
        CytoplexError::InvalidParameter {
            parameter,
            value,
            accepted,
        } => CytoplexError::InvalidParameter {
            parameter,
            value: format!("{value} (modality '{name}')"),
            accepted,
        },
        CytoplexError::MemberExists {
            kind,
            name: member,
            existing,
        } => CytoplexError::MemberExists {
            kind: format!("modality '{name}': {kind}"),
            name: member,
            existing,
        },
        other => other,
    }
}
