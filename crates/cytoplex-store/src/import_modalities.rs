//! A 10x input split by feature type into a store with modalities (issue 55, format.md
//! §2.2).
//!
//! Does: check the modalities asked for ([`check_modalities`], before the input is opened)
//! against the feature types of the input, give each modality its own feature table, and
//! write all of them from one pass over the matrix: each cell block is read once, and every
//! modality's writer gets its part of it.
//! Does not: guess modalities, leave out a feature type that none of them names, or read an
//! input (see `import_10x` and `import_mtx`).
//!
//! Memory: that of a plain import, and a copy of one cell block's entries of one modality
//! at a time. Each modality's writer holds its own unwritten entries (see `store_writer`).

use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, IdxCa, IdxSize, NewChunkedArray, PolarsError};

use crate::aligned_buffer::AlignedBuffer;
use crate::cell_block::{CellBlock, CellBlockParts, CellData, CellValues};
use crate::import_convert::{ConvertOptions, Import, layer_specs};
use crate::import_ids::{OnDuplicateIds, suffix_ids};
use crate::import_symbols::add_symbols;
use crate::modalities::MODALITY_KIND;
use crate::names::validate_member_name;
use crate::store_json::ImportSource;
use crate::store_writer::StoreWriter;
use crate::table_axis::TableAxis;
use crate::table_check::{PlainStrings, check_table};
use crate::tiling::Tiling;

/// The feature column that holds the feature types, in both kinds of 10x input.
const FEATURE_TYPE: &str = "feature_type";

/// Check `modalities`, pairs of a modality's name and its feature type, on their own.
///
/// # Errors
/// `CP-E104` if there are none or two have one feature type, `CP-E102` for a bad name,
/// `CP-E103` for two names that differ only in case.
pub(crate) fn check_modalities(modalities: &[(String, String)]) -> Result<(), CytoplexError> {
    if modalities.is_empty() {
        return Err(CytoplexError::InvalidParameter {
            parameter: "modalities".to_owned(),
            value: "{}".to_owned(),
            accepted: "a name for each feature type of the input, such as {'rna': 'Gene \
                       Expression', 'protein': 'Antibody Capture'}, or left out to import \
                       one matrix"
                .to_owned(),
        });
    }
    for (position, (name, feature_type)) in modalities.iter().enumerate() {
        validate_member_name(MODALITY_KIND, name)?;
        for (earlier, earlier_type) in &modalities[..position] {
            if earlier.eq_ignore_ascii_case(name) {
                return Err(CytoplexError::MemberExists {
                    kind: MODALITY_KIND.to_owned(),
                    name: name.clone(),
                    existing: earlier.clone(),
                });
            }
            if earlier_type == feature_type {
                return Err(CytoplexError::InvalidParameter {
                    parameter: format!("modalities['{name}']"),
                    value: format!("'{feature_type}'"),
                    accepted: format!(
                        "a feature type of its own; modalities['{earlier}'] has this one"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Where each feature of the input goes.
struct Split {
    /// By feature of the input: its modality, and its position among that one's features.
    targets: Vec<(usize, u32)>,
    /// By modality: its features' positions in the input, increasing.
    features: Vec<Vec<IdxSize>>,
}

impl Split {
    /// Sort the features of `table`, the input's feature table, by the feature types that
    /// `modalities` names. `path` is the input's, for errors.
    ///
    /// # Errors
    /// - `CP-E120` if the input has no feature types or only one, or has features of a type
    ///   (or of none) that no modality takes.
    /// - `CP-E104` if a modality's feature type is not in the input.
    fn new(
        table: &DataFrame,
        modalities: &[(String, String)],
        path: &str,
    ) -> Result<Self, CytoplexError> {
        let unsupported = |problem: String, accepted: String| CytoplexError::UnsupportedInput {
            path: path.to_owned(),
            problem,
            accepted,
        };
        let types = table
            .column(FEATURE_TYPE)
            .ok()
            .and_then(|column| column.str().ok())
            .ok_or_else(|| {
                unsupported(
                    "modalities needs the feature types of the input, and it has none".to_owned(),
                    "leave modalities out to import it as one matrix; Cell Ranger 3 and later \
                     write feature types (matrix/features/feature_type, or the third column of \
                     features.tsv)"
                        .to_owned(),
                )
            })?;
        // In the order of the input; few, so a list is enough.
        let mut found: Vec<(Option<&str>, u64)> = Vec::new();
        let mut targets = Vec::with_capacity(types.len());
        let mut features = vec![Vec::new(); modalities.len()];
        for (feature, feature_type) in types.iter().enumerate() {
            match found.iter_mut().find(|(known, _)| *known == feature_type) {
                Some((_, count)) => *count += 1,
                None => found.push((feature_type, 1)),
            }
            let Some(modality) = modalities
                .iter()
                .position(|(_, wanted)| Some(wanted.as_str()) == feature_type)
            else {
                continue; // An error below.
            };
            targets.push((modality, features[modality].len() as u32));
            features[modality].push(feature as IdxSize);
        }
        let known: Vec<String> = found
            .iter()
            .filter_map(|(known, _)| known.map(|known| format!("'{known}'")))
            .collect();
        for ((name, wanted), features) in modalities.iter().zip(&features) {
            if features.is_empty() {
                return Err(CytoplexError::InvalidParameter {
                    parameter: format!("modalities['{name}']"),
                    value: format!("'{wanted}'"),
                    accepted: if known.is_empty() {
                        format!("left out: '{path}' has no features of any type")
                    } else {
                        format!("one of the feature types of '{path}': {}", known.join(", "))
                    },
                });
            }
        }
        let left: Vec<String> = found
            .iter()
            .filter(|(known, _)| {
                !modalities
                    .iter()
                    .any(|(_, wanted)| Some(wanted.as_str()) == *known)
            })
            .map(|(known, count)| match known {
                Some(known) => format!("'{known}' ({count} features)"),
                None => format!("no feature type ({count} features)"),
            })
            .collect();
        if !left.is_empty() {
            return Err(unsupported(
                format!(
                    "modalities leaves out what the input holds: {}",
                    left.join(", ")
                ),
                "give every feature type a modality, so that nothing is dropped unseen, or leave \
                 modalities out to import one matrix and filter it by feature_type"
                    .to_owned(),
            ));
        }
        // One modality alone is an ordinary store (format.md §2.2), which has no names.
        if let ([(name, only)], [_]) = (modalities, found.as_slice()) {
            return Err(unsupported(
                format!("all its features are of the type '{only}', so there is nothing to split"),
                format!(
                    "leave modalities out: the store then holds this one matrix, and \
                     cytoplex.scan gives what modality('{name}') would"
                ),
            ));
        }
        Ok(Self { targets, features })
    }

    /// The entries of `block`, over all features of the input, that belong to `modality`.
    fn part(&self, block: &CellBlock, modality: usize) -> Result<CellBlock, CytoplexError> {
        let belongs = |feature: &&u32| self.targets[**feature as usize].0 == modality;
        let nnz = block.indices().iter().filter(belongs).count();
        let mut indptr = AlignedBuffer::with_capacity(block.indptr().len());
        let mut indices = AlignedBuffer::with_capacity(nnz);
        indptr.push(0);
        for row in block.indptr().windows(2) {
            // Positions grow with the feature, so the row stays sorted.
            for &feature in &block.indices()[row[0] as usize..row[1] as usize] {
                let (target, position) = self.targets[feature as usize];
                if target == modality {
                    indices.push(position);
                }
            }
            indptr.push(indices.len() as u64);
        }
        let data = match block.data() {
            CellValues::F32(values) => CellData::F32(self.values(block, values, modality, nnz)),
            CellValues::U32(values) => CellData::U32(self.values(block, values, modality, nnz)),
        };
        let parts = CellBlockParts {
            indptr,
            indices,
            data,
        };
        CellBlock::from_parts(parts, self.features[modality].len() as u64)
    }

    /// The `nnz` values of `block` that belong to `modality`.
    fn values<T: bytemuck::Pod>(
        &self,
        block: &CellBlock,
        values: &[T],
        modality: usize,
        nnz: usize,
    ) -> AlignedBuffer<T> {
        let mut kept = AlignedBuffer::with_capacity(nnz);
        for (&feature, &value) in block.indices().iter().zip(values) {
            if self.targets[feature as usize].0 == modality {
                kept.push(value);
            }
        }
        kept
    }
}

/// Write `import` to `target` as a store with `modalities`. Every modality has all cells
/// and the whole cell table, which is the joint level's too. `source` is asked for the
/// input's record once the matrix is read.
///
/// # Errors
/// Those of [`Split::new`], and of [`convert`](crate::convert) for the tables and options.
pub(crate) fn write_modalities(
    mut import: Import<'_>,
    modalities: &[(String, String)],
    path: &str,
    source: &dyn Fn() -> Result<ImportSource, CytoplexError>,
    target: &std::path::Path,
    options: &ConvertOptions,
) -> Result<(), CytoplexError> {
    let split = Split::new(&import.features, modalities, path)?;
    let failed = |error: PolarsError| CytoplexError::StoreIo {
        operation: "split the feature table".to_owned(),
        path: path.to_owned(),
        detail: error.to_string(),
    };
    let suffix = options.on_duplicate_ids == OnDuplicateIds::Suffix;
    if suffix {
        suffix_ids(&mut import.cells, TableAxis::Cells)?;
    }
    check_table(TableAxis::Cells, &import.cells, PlainStrings::Allowed)?;
    let mut tables = Vec::with_capacity(modalities.len());
    for rows in &split.features {
        let rows = IdxCa::from_slice("rows".into(), rows);
        let mut table = import.features.take(&rows).map_err(failed)?;
        // Feature IDs are unique within a modality, not across them.
        if suffix {
            suffix_ids(&mut table, TableAxis::Features)?;
        }
        add_symbols(&mut table, options.symbol.as_deref())?;
        tables.push(table);
    }

    let specs = layer_specs(&import.layers, options);
    let Tiling {
        cell_block_size,
        feature_block_size,
    } = options.tiling;
    let id_column = TableAxis::Features.id_column();
    let no_features = import.features.select([id_column]).map_err(failed)?.clear();
    let mut root = StoreWriter::create_as(
        options.layout,
        target,
        &no_features,
        &[],
        options.tiling,
        options.overwrite,
    )?;
    let mut writers = modalities
        .iter()
        .zip(&tables)
        .map(|((name, _), table)| root.modality(name, table, &specs, feature_block_size))
        .collect::<Result<Vec<_>, CytoplexError>>()?;
    let n_cells = import.cells.height() as u64;
    let mut start = 0;
    while start < n_cells {
        let end = (start + cell_block_size).min(n_cells);
        let blocks = import
            .layers
            .iter_mut()
            .map(|layer| layer.source.read_rows(start, end))
            .collect::<Result<Vec<_>, CytoplexError>>()?;
        for (modality, writer) in writers.iter_mut().enumerate() {
            let parts = blocks
                .iter()
                .map(|block| split.part(block, modality))
                .collect::<Result<Vec<_>, CytoplexError>>()?;
            writer.push(&parts)?;
        }
        start = end;
    }
    let whole = source()?;
    drop(import.layers);
    for (writer, (_, feature_type)) in writers.into_iter().zip(modalities) {
        let part = ImportSource {
            member: Some(feature_type.clone()),
            ..whole.clone()
        };
        writer.finish(&import.cells, Some(&part))?;
    }
    root.finish(&import.cells, Some(&whole))
}
