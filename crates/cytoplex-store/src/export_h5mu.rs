//! MuData output (issue 59): the modalities of a store and its joint level as one `.h5mu` file
//! (format.md §12.2).
//!
//! Does: [`H5muWriter`] holds the file while its parts are written, one after another. Each
//! modality is the AnnData that `sink_h5ad` writes for it, in the group `mod/<name>`, by the
//! same writers: [`H5adWriter`] from a stream ([`H5muWriter::modality`]) or the export of a store
//! ([`H5muWriter::export_modality`]). [`H5muWriter::finish_checked`] adds the joint level, as the
//! global `obs`, `obsm` and `obsp`, and what `mudata` 0.4 writes to link the parts, worked out
//! from the IDs: `obsmap` and `varmap` (positions from 1, 0 for absent), the same as true/false
//! in `obsm` and `varm`, a global `var` of feature IDs, `mod-order`, `axis` 0 and the 512 bytes
//! that name the format. The file is written next to the target and renamed into place when
//! complete.
//! Does not: copy columns of the modalities into the global tables, which `mudata` 0.4 does only
//! when asked (`pull_obs`), or write `.zarr` folders.
//!
//! Memory: that of the writer of one modality at a time; to finish, the joint tables, embeddings
//! and graphs, and the IDs of the joint cells, of one modality's cells and of all features.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use cytoplex_core::AtlasSchema;
use cytoplex_error::CytoplexError;
use hdf5_metno::types::VarLenUnicode;
use polars::prelude::{Column, DataFrame, NamedFrom, Series};

use crate::atomic_file::AtomicFile;
use crate::commit_check::CommitCheck;
use crate::embedding_io::Embedding;
use crate::export_h5::{H5Out, MUDATA_HEADER_BYTES};
use crate::export_h5ad::{
    SinkH5adOptions, export_part, write_embeddings_and_graphs, write_varp_and_uns,
};
use crate::export_h5ad_table::{check_column_name, write_table};
use crate::export_images::write_spatial;
use crate::graph_io::Graph;
use crate::h5ad_writer::H5adWriter;
use crate::image_io::ImageLibrary;
use crate::modalities::check_modality_names;
use crate::store_writer::{LayerSpec, check_members};
use crate::table_axis::TableAxis;
use crate::table_check::{PlainStrings, check_table};

/// The version of the MuData encoding written (mudata 0.1 to 0.4).
const ENCODING_VERSION: &str = "0.1.0";

/// What the file names as its writer.
const CREATOR: &str = "cytoplex";

/// The encoding of the arrays that link the parts.
const ARRAY: (&str, &str) = ("array", "0.2.0");

/// Shared feature names a warning lists; it counts the others.
const NAMED_FEATURES: usize = 5;

/// An `.h5mu` file being written, one part after another.
///
/// Nothing exists at the target until [`H5muWriter::finish_checked`] succeeds; dropping the
/// writer, or any error, deletes its temporary file.
pub struct H5muWriter {
    out: H5Out,
    /// The modalities, in the file's order.
    names: Vec<String>,
    /// Those started so far.
    written: Vec<String>,
    ordered: Vec<String>,
    embeddings: Vec<Embedding>,
    graphs: Vec<Graph>,
    images: Vec<ImageLibrary>,
    // Last, so dropped last: `out` keeps the temporary file open, and Windows removes no open
    // file.
    file: AtomicFile,
}

impl H5muWriter {
    /// Start writing an `.h5mu` file of the modalities `names` to `target`. With `overwrite`, an
    /// existing file there is replaced once the new one is complete.
    ///
    /// # Errors
    /// - `CP-E102`, `CP-E103` for names the modalities of a store cannot have.
    /// - `CP-E123` if `target` exists (and `overwrite` is off, or it is a directory or store).
    /// - `CP-E110` if the file system fails.
    pub fn create(target: &Path, names: &[String], overwrite: bool) -> Result<Self, CytoplexError> {
        check_modality_names(names)?;
        let file = AtomicFile::create(target, overwrite)?;
        let out = H5Out::create_after(MUDATA_HEADER_BYTES, file.path(), target)?;
        let order: Vec<&str> = names.iter().map(String::as_str).collect();
        let group = out.plain_group("mod")?;
        out.attr_strings("mod", &group, "mod-order", &order)?;
        Ok(Self {
            out,
            names: names.to_vec(),
            written: Vec::new(),
            ordered: Vec::new(),
            embeddings: Vec::new(),
            graphs: Vec::new(),
            images: Vec::new(),
            file,
        })
    }

    /// Check the names in `schema`, that of modality `modality` or of the joint level (`None`),
    /// before anything is computed for them.
    ///
    /// # Errors
    /// `CP-E124` for a column the file cannot hold, or a joint embedding named like a modality.
    pub fn check_names(
        &self,
        modality: Option<&str>,
        schema: &AtlasSchema,
    ) -> Result<(), CytoplexError> {
        let part = modality.map(|name| self.out.part(name));
        let out = part.as_ref().unwrap_or(&self.out);
        for (axis, table) in [
            (TableAxis::Cells, &schema.cells),
            (TableAxis::Features, &schema.features),
        ] {
            let columns = table.columns.iter().map(|column| column.name.as_str());
            for name in columns.filter(|name| *name != axis.id_column()) {
                check_column_name(out, axis, name)?;
            }
        }
        if modality.is_none() {
            for embedding in &schema.embeddings {
                self.check_embedding(&embedding.name)?;
            }
        }
        Ok(())
    }

    /// `CP-E124` if the joint embedding `name` is named like a modality.
    fn check_embedding(&self, name: &str) -> Result<(), CytoplexError> {
        if !self.names.iter().any(|modality| modality == name) {
            return Ok(());
        }
        Err(self.out.unsupported(
            &format!("the joint embedding '{name}'"),
            "a MuData keeps under the name of a modality in obsm which cells it has",
            "write the embedding under a name that no modality has (with_embedding)",
        ))
    }

    /// Start writing modality `name` from a stream of blocks, as [`H5adWriter::create`] starts a
    /// file of its own. Finish it before the next part.
    ///
    /// # Errors
    /// Those of [`H5adWriter::create`] but for the target's; `CP-E109` if `name` is not one of
    /// the modalities, `CP-E103` if it was written before.
    pub fn modality(
        &mut self,
        name: &str,
        features: &DataFrame,
        layers: &[LayerSpec],
        x_layer: Option<&str>,
        max_cells: u64,
    ) -> Result<H5adWriter, CytoplexError> {
        let part = self.part(name)?;
        H5adWriter::in_file(part, features, layers, x_layer, max_cells)
    }

    /// Write the whole store at `store` as modality `name`, as [`crate::sink_h5ad`] writes it into
    /// a file of its own: for one whose positions may not fit int32 ([`H5adWriter::fits`]).
    ///
    /// # Errors
    /// Those of [`crate::sink_h5ad`] and [`H5muWriter::modality`].
    pub fn export_modality(
        &mut self,
        name: &str,
        store: &Path,
        options: &SinkH5adOptions,
    ) -> Result<(), CytoplexError> {
        let part = self.part(name)?;
        export_part(&part, store, options)
    }

    fn part(&mut self, name: &str) -> Result<H5Out, CytoplexError> {
        if !self.names.iter().any(|known| known == name) {
            return Err(CytoplexError::MissingMember {
                kind: "modality".to_owned(),
                name: name.to_owned(),
                store: self.out.target.clone(),
                suggestions: Vec::new().into(),
            });
        }
        if self.written.iter().any(|written| written == name) {
            return Err(CytoplexError::MemberExists {
                kind: "modality".to_owned(),
                name: name.to_owned(),
                existing: name.to_owned(),
            });
        }
        self.written.push(name.to_owned());
        Ok(self.out.part(name))
    }

    /// Record the `Enum` column `column` of the joint cell table as ordered.
    pub fn mark_ordered(&mut self, column: &str) {
        self.ordered.push(column.to_owned());
    }

    /// Write the joint `embedding` under `obsm`; held until the file is finished.
    pub fn add_embedding(&mut self, embedding: Embedding) {
        self.embeddings.push(embedding);
    }

    /// Write the joint `graph` under `obsp`; held until the file is finished.
    pub fn add_graph(&mut self, graph: Graph) {
        self.graphs.push(graph);
    }

    /// Write the joint tissue images under `uns["spatial"]`; read when the file is finished.
    pub fn add_images(&mut self, libraries: Vec<ImageLibrary>) {
        self.images.extend(libraries);
    }

    /// Finish the file, whose modalities are written, with the joint cell table `cells` and move
    /// it to the target; `before_commit` runs right before that. Returns what a user should know
    /// about feature names that several modalities have, if any.
    ///
    /// # Errors
    /// - `CP-E111`, `CP-E112` or `CP-E101` if `cells` breaks format.md §5; `CP-E102`, `CP-E103`
    ///   or `CP-E104` for a bad embedding or graph.
    /// - `CP-E113` if a modality has a cell that `cells` lacks.
    /// - `CP-E124` for a name or string the file cannot hold.
    /// - `CP-E110` if a modality was not written or the file system fails; `CP-E123` if the
    ///   target appeared meanwhile and may not be replaced.
    /// - The error of `before_commit`.
    pub fn finish_checked(
        mut self,
        cells: &DataFrame,
        before_commit: CommitCheck<'_>,
    ) -> Result<Option<String>, CytoplexError> {
        if let Some(name) = self.names.iter().find(|name| !self.written.contains(name)) {
            return Err(self
                .out
                .write_error(&format!("mod/{name}"), "the modality was not written"));
        }
        check_table(TableAxis::Cells, cells, PlainStrings::Allowed)?;
        check_members(&self.embeddings, &self.graphs, cells.height() as u64, 0)?;
        for embedding in &self.embeddings {
            self.check_embedding(&embedding.name)?;
        }
        let images = std::mem::take(&mut self.images);
        let out = &self.out;
        let ordered: Vec<&str> = self.ordered.iter().map(String::as_str).collect();
        write_table(out, "obs", TableAxis::Cells, cells, &ordered)?;
        write_embeddings_and_graphs(out, &self.embeddings, &self.graphs)?;
        write_varp_and_uns(out, None)?;
        write_spatial(out, &images, before_commit)?;
        self.link_cells(cells)?;
        let shared = self.link_features()?;
        out.root(("mudata", ENCODING_VERSION))?;
        out.attr_scalar("", &out.file, "axis", &0_i64)?;
        out.attr_str("", &out.file, "encoder", CREATOR)?;
        out.attr_str("", &out.file, "encoder-version", env!("CARGO_PKG_VERSION"))?;
        let Self { out, file, .. } = self;
        let target = out.target.clone();
        out.close()?;
        write_header(file.path()).map_err(|error| CytoplexError::StoreIo {
            operation: "write the header of".to_owned(),
            path: target,
            detail: error.to_string(),
        })?;
        file.commit(before_commit)?;
        Ok(shared)
    }

    /// `obsmap`, and the arrays in `obsm` that say which cells a modality has.
    fn link_cells(&self, cells: &DataFrame) -> Result<(), CytoplexError> {
        self.out.group("obsmap", ("dict", "0.1.0"))?;
        let failed = |error: polars::error::PolarsError| self.out.write_error("obsmap", error);
        let ids = cells
            .column(TableAxis::Cells.id_column())
            .and_then(|column| column.str())
            .map_err(failed)?;
        let ids: Vec<&str> = ids.iter().map(Option::unwrap_or_default).collect();
        // Made for the first modality with other cells than these, in this order.
        let mut rows: Option<HashMap<&str, usize>> = None;
        for name in &self.names {
            let own = self.ids(name, TableAxis::Cells)?;
            let map = if own
                .iter()
                .map(VarLenUnicode::as_str)
                .eq(ids.iter().copied())
            {
                (0..ids.len()).map(position_in_map).collect()
            } else {
                let rows = rows.get_or_insert_with(|| {
                    ids.iter().enumerate().map(|(row, id)| (*id, row)).collect()
                });
                let mut map = vec![0_u32; ids.len()];
                for (position, id) in own.iter().enumerate() {
                    let row = rows
                        .get(id.as_str())
                        .ok_or_else(|| CytoplexError::CorruptTable {
                            path: "cells.parquet".to_owned(),
                            problem: format!(
                                "cell '{}' of modality '{name}' is not in the joint cell table",
                                id.as_str()
                            ),
                        })?;
                    map[*row] = position_in_map(position);
                }
                map
            };
            self.write_map(name, "obsmap", "obsm", &map)?;
        }
        Ok(())
    }

    /// The global `var`, `varmap` and the arrays in `varm`: the features of one modality after
    /// those of another. Returns the warning about names that several have.
    ///
    /// `mudata` tells such features apart by `varmap`, so `var` needs nothing but the names.
    fn link_features(&self) -> Result<Option<String>, CytoplexError> {
        self.out.group("varmap", ("dict", "0.1.0"))?;
        let mut features: Vec<String> = Vec::new();
        let mut ranges = Vec::with_capacity(self.names.len());
        for name in &self.names {
            let start = features.len();
            let own = self.ids(name, TableAxis::Features)?;
            features.extend(own.iter().map(|id| id.as_str().to_owned()));
            ranges.push(start..features.len());
        }
        for (name, range) in self.names.iter().zip(&ranges) {
            let mut map = vec![0_u32; features.len()];
            for (position, value) in map[range.clone()].iter_mut().enumerate() {
                *value = position_in_map(position);
            }
            self.write_map(name, "varmap", "varm", &map)?;
        }
        let mut holders: HashMap<&str, Vec<&str>> = HashMap::with_capacity(features.len());
        for (name, range) in self.names.iter().zip(&ranges) {
            for id in &features[range.clone()] {
                holders.entry(id).or_default().push(name);
            }
        }
        let mut shared: Vec<(&str, &[&str])> = Vec::new();
        for (name, range) in self.names.iter().zip(&ranges) {
            for id in &features[range.clone()] {
                let holders = holders[id.as_str()].as_slice();
                // Listed once, where the first modality has it.
                if holders.len() > 1 && holders[0] == name {
                    shared.push((id, holders));
                }
            }
        }
        let warning = shared_features_warning(&shared);
        let id_column = TableAxis::Features.id_column();
        let table = DataFrame::new(
            features.len(),
            vec![Column::from(Series::new(id_column.into(), &features))],
        )
        .map_err(|error| self.out.write_error("var", error))?;
        write_table(&self.out, "var", TableAxis::Features, &table, &[])?;
        Ok(warning)
    }

    /// Write `map`, the positions of one axis of modality `name`, and where it has any.
    fn write_map(
        &self,
        name: &str,
        maps: &str,
        arrays: &str,
        map: &[u32],
    ) -> Result<(), CytoplexError> {
        self.out
            .dataset(&format!("{maps}/{name}"), map, Some(ARRAY))?;
        let present: Vec<bool> = map.iter().map(|position| *position > 0).collect();
        self.out
            .matrix(&format!("{arrays}/{name}"), (present.len(), 1), &present)
    }

    /// The IDs of modality `name` as they were written.
    fn ids(&self, name: &str, axis: TableAxis) -> Result<Vec<VarLenUnicode>, CytoplexError> {
        let table = match axis {
            TableAxis::Cells => "obs",
            TableAxis::Features => "var",
        };
        let member = format!("mod/{name}/{table}/{}", axis.id_column());
        self.out
            .file
            .dataset(&member)
            .and_then(|dataset| dataset.read_raw::<VarLenUnicode>())
            .map_err(|error| CytoplexError::StoreIo {
                operation: format!("read back member '/{member}' of"),
                path: self.out.target.clone(),
                detail: error.to_string(),
            })
    }
}

/// A row or column number as `obsmap` and `varmap` hold it. Axes are below `u32::MAX`
/// (format.md §4.5).
fn position_in_map(position: usize) -> u32 {
    position as u32 + 1
}

/// The bytes `mudata` looks for at the start of a file.
fn write_header(path: &Path) -> std::io::Result<()> {
    let mut header = format!(
        "MuData (format-version={ENCODING_VERSION};creator={CREATOR};creator-version={})",
        env!("CARGO_PKG_VERSION")
    )
    .into_bytes();
    header.resize(MUDATA_HEADER_BYTES as usize, 0);
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)?
        .write_all(&header)
}

/// What to say about the features `shared`, each with the modalities that have it.
fn shared_features_warning(shared: &[(&str, &[&str])]) -> Option<String> {
    if shared.is_empty() {
        return None;
    }
    let mut named: Vec<String> = shared
        .iter()
        .take(NAMED_FEATURES)
        .map(|(id, modalities)| format!("'{id}' ({})", modalities.join(", ")))
        .collect();
    if shared.len() > NAMED_FEATURES {
        named.push(format!("and {} more", shared.len() - NAMED_FEATURES));
    }
    Some(format!(
        "{} feature name(s) occur in more than one modality: {}. The file keeps them apart, but \
         mudata will warn that var_names are not unique, and a name alone does not say which \
         feature is meant; mdata.var_names_make_unique() puts the modality before every name",
        shared.len(),
        named.join(", ")
    ))
}
