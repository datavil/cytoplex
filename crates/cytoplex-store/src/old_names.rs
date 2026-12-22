//! The names a store of format 0.1 or 0.2 gives its second axis (format.md §11.2).
//!
//! Does: say, from a store's `format_version`, whether it names that axis `genes` (0.1 and
//! 0.2) or `features` (from 0.3), and translate its table file, ID column and axis
//! attribute, and its `schema.json`, so every reader sees today's names only.
//! Does not: write old names (every writer writes the current format), or check the
//! version (see `store_version`).

use std::path::Path;

use serde_json::{Map, Value};
use zarrs::filesystem::FilesystemStore;

use cytoplex_core::Axis;

use crate::embedding_io::axis_name;
use crate::store_version::{FORMAT_VERSION_0_1, FORMAT_VERSION_0_2, check_format_version};
use crate::table_axis::TableAxis;

/// The ID column of the second axis today, and before 0.3.
const ID: &str = "feature_id";
const OLD_ID: &str = "gene_id";

/// Which names a store uses for its second axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StoreNames {
    /// `features.parquet`, `feature_id`, `n_features`: format 0.3.
    Features,
    /// `genes.parquet`, `gene_id`, `n_genes`: formats 0.1 and 0.2.
    Genes,
}

impl StoreNames {
    /// The names of the local store at `store`. Today's when its version cannot be read:
    /// opening a store checks the version, and the callers here report what they miss.
    pub(crate) fn of_store(store: &Path) -> Self {
        let version = FilesystemStore::new(store)
            .ok()
            .and_then(|storage| check_format_version(&storage, "").ok());
        match version.as_deref() {
            Some(FORMAT_VERSION_0_1 | FORMAT_VERSION_0_2) => Self::Genes,
            _ => Self::Features,
        }
    }

    /// The file of the `axis` table.
    pub(crate) fn table_file(self, axis: TableAxis) -> &'static str {
        match (self, axis) {
            (Self::Genes, TableAxis::Features) => "genes.parquet",
            _ => axis.file_name(),
        }
    }

    /// The `axis` attribute of an embedding or a graph.
    pub(crate) fn axis_attribute(self, axis: Axis) -> &'static str {
        match (self, axis) {
            (Self::Genes, Axis::Features) => "genes",
            _ => axis_name(axis),
        }
    }

    /// Today's name of the stored column `name` of the `axis` table, and the stored name
    /// of today's column `name`: the two are one swap. An old gene table may have a column
    /// of its own named `feature_id`, which was not reserved then; it is read as `gene_id`,
    /// so no column is lost and none is there twice.
    pub(crate) fn swap_column(self, axis: TableAxis, name: &str) -> &str {
        match (self, axis, name) {
            (Self::Genes, TableAxis::Features, OLD_ID) => ID,
            (Self::Genes, TableAxis::Features, ID) => OLD_ID,
            _ => name,
        }
    }

    /// `schema`, a parsed `schema.json`, with today's keys, axis names and gene columns. A
    /// key it has under both names, or a value of the wrong type, is left as it is, for the
    /// typed reader to refuse.
    pub(crate) fn current_schema(self, mut schema: Value) -> Value {
        let (Self::Genes, Some(keys)) = (self, schema.as_object_mut()) else {
            return schema;
        };
        rename_key(keys, "n_genes", "n_features");
        rename_key(keys, "genes", "features");
        if let Some(tiling) = keys.get_mut("tiling").and_then(Value::as_object_mut) {
            rename_key(tiling, "gene_block_size", "feature_block_size");
        }
        for group in ["embeddings", "graphs"] {
            for member in entries(keys.get_mut(group)) {
                if member.get("axis").and_then(Value::as_str) == Some("genes") {
                    member["axis"] = Value::from(axis_name(Axis::Features));
                }
            }
        }
        let columns = keys
            .get_mut("features")
            .and_then(|table| table.get_mut("columns"));
        for column in entries(columns) {
            if let Some(name) = column.get("name").and_then(Value::as_str) {
                let name = self.swap_column(TableAxis::Features, name).to_owned();
                column["name"] = Value::from(name);
            }
        }
        schema
    }
}

/// The objects of a JSON list; none if `value` is no list.
fn entries(value: Option<&mut Value>) -> impl Iterator<Item = &mut Value> {
    value
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .filter(|entry| entry.is_object())
}

/// `keys` with `old` under the name `new`, unless both are there.
fn rename_key(keys: &mut Map<String, Value>, old: &str, new: &str) {
    if !keys.contains_key(new)
        && let Some(value) = keys.remove(old)
    {
        keys.insert(new.to_owned(), value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// An old gene table with a column named `feature_id`: both columns are read, each once.
    #[test]
    fn the_id_column_and_a_column_named_feature_id_swap() {
        let names = StoreNames::Genes;
        for (old, today) in [
            ("gene_id", "feature_id"),
            ("feature_id", "gene_id"),
            ("symbol", "symbol"),
        ] {
            assert_eq!(names.swap_column(TableAxis::Features, old), today);
            assert_eq!(names.swap_column(TableAxis::Features, today), old);
            assert_eq!(names.swap_column(TableAxis::Cells, old), old);
            assert_eq!(
                StoreNames::Features.swap_column(TableAxis::Features, old),
                old
            );
        }
    }

    #[test]
    fn an_old_schema_gets_todays_names_and_a_new_one_stays() {
        let old = json!({
            "n_cells": 1, "n_genes": 2,
            "tiling": {"cell_block_size": 4, "gene_block_size": 2},
            "cells": {"columns": [{"name": "gene_id"}, {"name": "n_genes"}]},
            "genes": {"columns": [{"name": "gene_id"}, {"name": "feature_id"}]},
            "embeddings": [{"name": "genes", "axis": "genes"}, {"name": "x", "axis": "cells"}],
            "graphs": []
        });
        let today = json!({
            "n_cells": 1, "n_features": 2,
            "tiling": {"cell_block_size": 4, "feature_block_size": 2},
            "cells": {"columns": [{"name": "gene_id"}, {"name": "n_genes"}]},
            "features": {"columns": [{"name": "feature_id"}, {"name": "gene_id"}]},
            "embeddings": [{"name": "genes", "axis": "features"}, {"name": "x", "axis": "cells"}],
            "graphs": []
        });
        assert_eq!(StoreNames::Genes.current_schema(old.clone()), today);
        assert_eq!(StoreNames::Features.current_schema(old.clone()), old);
        // Text of any other shape is left for the typed reader to refuse.
        for odd in [json!([1]), json!({"tiling": 3, "genes": {"columns": 1}})] {
            StoreNames::Genes.current_schema(odd);
        }
    }
}
