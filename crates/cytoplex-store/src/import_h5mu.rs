//! MuData input (issue 58): an `.h5mu` file becomes a store with its modalities (format.md
//! §2.2, §12.1).
//!
//! Does: tell a MuData by its content ([`holds_mudata`]); read each `mod/<name>` with the
//! `.h5ad` importer, in the order of `mod-order`; make the global `obs`, `obsm` and `obsp` the
//! joint level, in the file's cell order; match each modality's cells to it by ID. Columns of
//! the global `obs` named `<modality>:<column>` are left out if the modality has the same
//! values, else moved to it ([`Joint::take_modality_columns`]). What a store cannot hold is
//! named in the list returned.
//! Does not: read files whose modalities do not share their cells (`axis` 1 or -1), a MuData
//! within a MuData, Zarr folders, or `uns`, `var`, `varm` and `varp` of the whole (they are
//! named as left out where they hold more than copies).
//!
//! Memory: the tables of all modalities, so everything about them is checked before a matrix is
//! read; then what the `.h5ad` import of one modality takes, one after another.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::Path;

use cytoplex_error::CytoplexError;
use hdf5_metno::File;
use polars::prelude::{
    ChunkCompareEq, Column, DataFrame, DataType, IdxCa, IdxSize, NamedFrom, NewChunkedArray,
    PolarsError, Series,
};

use crate::image_io::ImageLibrary;
use crate::import_convert::{ConvertOptions, Import, fill_store, layer_specs};
use crate::import_file::{InputFile, attr_i64, attr_string, attr_strings, read_all, read_rows};
use crate::import_h5;
use crate::import_h5ad::{IdSource, RAW_MATRIX, column, index_values, read_dataframe, read_h5ad};
use crate::import_ids::{OnDuplicateIds, suffix_ids};
use crate::import_images::plan_images;
use crate::import_members::{ImportMember, MemberPlan, plan_members_of};
use crate::import_symbols::add_symbols;
use crate::import_zarr::is_mudata_zarr;
use crate::modalities::check_modality_names;
use crate::store_json::ImportSource;
use crate::store_storage::starts_as_zip;
use crate::store_writer::{StoreWriter, check_inputs};
use crate::table_axis::TableAxis;
use crate::table_check::{PlainStrings, check_table};

/// `ImportSource::kind` of a MuData file.
const KIND: &str = "h5mu";

/// What `mudata` writes at the start of a file, before the HDF5 part.
const HEADER: &[u8] = b"MuData";

/// The version of the MuData encoding this importer reads (mudata 0.1 to 0.4).
const VERSION: &str = "0.1.0";

/// What to do with a file that is no MuData this importer knows.
const ACCEPTED: &str = "pass an .h5mu file written by mudata; a file with one AnnData needs the \
                        name .h5ad";

/// Whether the file at `path` is a MuData, whatever its name: it starts as `mudata` starts its
/// files, or its HDF5 root says so, or says nothing and holds `mod` and `obs`.
pub(crate) fn holds_mudata(path: &Path) -> bool {
    if !path.is_file() || starts_as_zip(path) {
        return false;
    }
    let mut start = Vec::new();
    let read = std::fs::File::open(path).and_then(|file| {
        use std::io::Read;
        file.take(HEADER.len() as u64).read_to_end(&mut start)
    });
    if read.is_ok() && start == HEADER {
        return true;
    }
    let Ok(file) = File::open(path) else {
        return false;
    };
    match import_h5::attr_string(&file, "encoding-type") {
        Some(kind) => is_mudata_encoding(&kind),
        None => file.group("mod").is_ok() && file.group("obs").is_ok(),
    }
}

/// `mudata` 0.4 writes `mudata`, earlier versions `MuData`.
fn is_mudata_encoding(kind: &str) -> bool {
    kind.eq_ignore_ascii_case("mudata")
}

/// Refuse a MuData where one atlas is scanned; anything else at `path` is no error here.
///
/// # Errors
/// `CP-E120` for a MuData file or Zarr folder, or a file named `.h5mu`, with the way to read it.
pub fn refuse_mudata(path: &Path) -> Result<(), CytoplexError> {
    let text = path.display().to_string();
    if path.is_dir() {
        return if is_mudata_zarr(path) {
            Err(zarr_folder(&text))
        } else {
            Ok(())
        };
    }
    let named = path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("h5mu"));
    if holds_mudata(path) || (named && path.is_file() && !starts_as_zip(path)) {
        return Err(CytoplexError::UnsupportedInput {
            path: text,
            problem: "a MuData file is not scanned in place".to_owned(),
            accepted: "convert it first: cytoplex.convert('data.h5mu', 'data.cpx'), then open the \
                       store with cytoplex.scan('data.cpx')"
                .to_owned(),
        });
    }
    Ok(())
}

/// The `CP-E120` error for a MuData Zarr folder.
pub(crate) fn zarr_folder(path: &str) -> CytoplexError {
    CytoplexError::UnsupportedInput {
        path: path.to_owned(),
        problem: "it is a MuData .zarr folder, and only MuData .h5mu files are read".to_owned(),
        accepted: "save it as a file: mudata.read_zarr(folder).write_h5mu('data.h5mu'), then \
                   convert that"
            .to_owned(),
    }
}

/// The `CP-E120` error for a MuData where one matrix is needed (`concat`).
pub(crate) fn not_one_matrix(path: &str) -> CytoplexError {
    CytoplexError::UnsupportedInput {
        path: path.to_owned(),
        problem: "a MuData file holds a matrix for each modality, not one".to_owned(),
        accepted: "convert it first, then pass the store, whose modalities are joined one by one \
                   with those of other stores, or one modality by its path, such as \
                   'data.cpx/modalities/rna'"
            .to_owned(),
    }
}

/// One modality, read up to its matrices.
struct Modality<'a> {
    name: String,
    import: Import<'a>,
    /// Its `obs` column named like the ID column, which its table cannot have.
    id_column: Option<Series>,
    /// The joint level's row of each of its cells.
    rows: Vec<IdxSize>,
}

/// Import the MuData in `file` into a new store at `target`; `hash` gives the SHA-256 of the
/// file. Returns what was left out, each as its path and why.
///
/// # Errors
/// Those of [`convert`](crate::convert).
pub(crate) fn convert_h5mu(
    file: &InputFile,
    hash: &dyn Fn() -> Result<String, CytoplexError>,
    target: &Path,
    options: &ConvertOptions,
) -> Result<Vec<String>, CytoplexError> {
    check_root(file)?;
    let names = modality_names(file)?;
    let suffix = options.on_duplicate_ids == OnDuplicateIds::Suffix;
    let mut joint = Joint::read(file)?;
    // Without the suffix, repeated IDs are an error here, before any modality is read.
    let repeated = joint.make_ids_unique(suffix)?;
    let views: Vec<InputFile> = names
        .iter()
        .map(|name| file.at_group(&format!("mod/{name}")))
        .collect();
    let raw = has_raw(file, &views, options)?;
    let mut modalities = Vec::with_capacity(names.len());
    for ((name, view), raw) in names.iter().zip(&views).zip(raw) {
        let mut import = read_h5ad(
            view,
            options.layer.as_deref(),
            options.raw_layer.as_deref().filter(|_| raw),
            IdSource::Index,
            options.memory_budget_bytes,
            options.tiling.cell_block_size,
        )?;
        for left in std::mem::take(&mut import.left_out) {
            joint.left_out.push(format!("mod/{name}/{left}"));
        }
        let rows = joint.match_cells(name, &mut import.cells, repeated)?;
        let id_column = joint.id_column(view, name)?;
        modalities.push(Modality {
            name: name.clone(),
            import,
            id_column,
            rows,
        });
    }
    joint.take_modality_columns(&mut modalities)?;
    joint.report_features(&modalities)?;
    prepare_features(file, &mut modalities, options)?;
    check_table(TableAxis::Cells, &joint.cells, PlainStrings::Allowed)?;
    for Modality { import, .. } in &modalities {
        check_table(TableAxis::Cells, &import.cells, PlainStrings::Allowed)?;
        let specs = layer_specs(&import.layers, options);
        check_inputs(&import.features, &specs, options.tiling)?;
    }
    let members = joint.members(&modalities)?;
    write(file, joint, members, modalities, hash, target, options)
}

/// Check that the root is that of a MuData whose modalities share their cells.
///
/// # Errors
/// `CP-E120` if it is not.
fn check_root(file: &InputFile) -> Result<(), CytoplexError> {
    let root = file.group("/", ACCEPTED)?;
    let kind = attr_string(&root, "encoding-type");
    if kind
        .as_deref()
        .is_some_and(|kind| !is_mudata_encoding(kind))
        || !file.exists("mod")
    {
        let found = kind.map_or_else(String::new, |kind| format!(", but encoding-type '{kind}'"));
        let problem = format!("it does not hold a MuData (a group 'mod' of modalities){found}");
        return Err(file.unsupported("/", &problem, ACCEPTED));
    }
    if let Some(version) = attr_string(&root, "encoding-version")
        && version != VERSION
    {
        let problem = format!("its MuData encoding has version '{version}', not '{VERSION}'");
        return Err(file.unsupported("/", &problem, "save it again with mudata 0.4"));
    }
    let apart = "save each modality on its own, mdata['name'].write_h5ad('name.h5ad'), and \
                 convert those";
    match attr_i64(&root, "axis", 0) {
        Some(0) => Ok(()),
        Some(1) => Err(file.unsupported(
            "/",
            "its axis is 1: its modalities share features and hold different cells, and those of \
             a store share cells",
            &format!("{apart}, or join them into one atlas with cytoplex.concat"),
        )),
        Some(-1) => Err(file.unsupported(
            "/",
            "its axis is -1: its modalities share both cells and features, as versions of one \
             matrix do, and those of a store have features of their own",
            apart,
        )),
        _ => Err(file.unsupported(
            "/",
            "its axis attribute is not 0, 1 or -1",
            "save the file again with mudata",
        )),
    }
}

/// The modalities in the order of the file's `mod-order`; those it does not list come last.
///
/// # Errors
/// `CP-E120` if there are none, or one is no AnnData; `CP-E102` and `CP-E103` for names a store
/// cannot have.
fn modality_names(file: &InputFile) -> Result<Vec<String>, CytoplexError> {
    let group = file.group("mod", ACCEPTED)?;
    let mut left = file.member_names("mod")?;
    let mut names = Vec::with_capacity(left.len());
    for name in attr_strings(&group, "mod-order").unwrap_or_default() {
        if let Some(position) = left.iter().position(|found| *found == name) {
            names.push(left.remove(position));
        }
    }
    names.append(&mut left);
    if names.is_empty() {
        return Err(file.unsupported("mod", "it has no modalities", ACCEPTED));
    }
    check_modality_names(&names)?;
    for name in &names {
        let member = format!("mod/{name}");
        let modality = file.group(&member, "every member of mod is an AnnData")?;
        let nested = attr_string(&modality, "encoding-type")
            .is_some_and(|kind| is_mudata_encoding(&kind))
            || file.exists(&format!("{member}/mod"));
        if nested {
            return Err(file.unsupported(
                &member,
                "this modality is a MuData itself, and a modality of a store cannot have \
                 modalities",
                &format!(
                    "save it as a file of its own, mdata['{name}'].write_h5mu('{name}.h5mu'), and \
                     convert it apart from the others"
                ),
            ));
        }
    }
    Ok(names)
}

/// Which modalities have a matrix for `raw_layer`: those with a `raw`.
///
/// # Errors
/// `CP-E120` if `raw_layer` is given and none has.
fn has_raw(
    file: &InputFile,
    views: &[InputFile],
    options: &ConvertOptions,
) -> Result<Vec<bool>, CytoplexError> {
    let found: Vec<bool> = views
        .iter()
        .map(|view| view.exists("raw") && view.exists(RAW_MATRIX))
        .collect();
    if options.raw_layer.is_some() && !found.contains(&true) {
        return Err(file.unsupported(
            "mod",
            "no modality has a raw matrix for raw_layer to name",
            "leave raw_layer out; layer names the matrix X of every modality",
        ));
    }
    Ok(found)
}

/// Unique feature IDs and symbols, each modality for itself.
///
/// # Errors
/// `CP-E112` if no modality has the column `symbol` names, or one cannot be the symbols.
fn prepare_features(
    file: &InputFile,
    modalities: &mut [Modality<'_>],
    options: &ConvertOptions,
) -> Result<(), CytoplexError> {
    let symbol = options.symbol.as_deref();
    let mut found = false;
    for Modality { import, .. } in modalities {
        if options.on_duplicate_ids == OnDuplicateIds::Suffix {
            suffix_ids(&mut import.features, TableAxis::Features)?;
        }
        if symbol.is_some_and(|symbol| import.features.column(symbol).is_ok()) {
            found = true;
            add_symbols(&mut import.features, symbol)?;
        }
    }
    match symbol {
        Some(symbol) if !found => Err(CytoplexError::InvalidTableColumn {
            axis: TableAxis::Features.as_str().to_owned(),
            column: symbol.to_owned(),
            problem: format!("does not exist in any modality of '{}'", file.path),
            accepted: "name a text column of the feature table of a modality as symbol=".to_owned(),
        }),
        _ => Ok(()),
    }
}

/// Write the checked parts, one modality after another. Nothing exists at `target` until all
/// of them are written.
fn write(
    file: &InputFile,
    mut joint: Joint<'_>,
    members: Vec<ImportMember<'_>>,
    modalities: Vec<Modality<'_>>,
    hash: &dyn Fn() -> Result<String, CytoplexError>,
    target: &Path,
    options: &ConvertOptions,
) -> Result<Vec<String>, CytoplexError> {
    let id_column = TableAxis::Features.id_column();
    let no_ids = Series::new(id_column.into(), Vec::<String>::new());
    let no_features =
        DataFrame::new(0, vec![no_ids.into()]).map_err(|error| file.read_error("var", error))?;
    let mut root = StoreWriter::create_as(
        options.layout,
        target,
        &no_features,
        &[],
        options.tiling,
        options.overwrite,
    )?;
    let whole = ImportSource {
        kind: KIND.to_owned(),
        path: file.path.clone(),
        sha256: hash()?,
        member: None,
    };
    for Modality { name, import, .. } in modalities {
        let specs = layer_specs(&import.layers, options);
        let writer = root.modality(
            &name,
            &import.features,
            &specs,
            options.tiling.feature_block_size,
        )?;
        let source = ImportSource {
            member: Some(format!("mod/{name}")),
            ..whole.clone()
        };
        fill_store(writer, import, &|| Ok(source.clone()), options)?;
    }
    for (axis, column) in &joint.ordered {
        root.mark_ordered(*axis, column);
    }
    root.add_images(std::mem::take(&mut joint.images));
    let mut members = members.iter().map(ImportMember::read);
    root.finish_with(&joint.cells, Some(&whole), &mut members)?;
    Ok(std::mem::take(&mut joint.left_out))
}

/// What a MuData holds for all modalities together.
struct Joint<'a> {
    file: &'a InputFile,
    /// The global `obs`.
    cells: DataFrame,
    /// The IDs of `cells` as the file has them, before any suffix.
    ids: Vec<Option<String>>,
    ordered: Vec<(TableAxis, String)>,
    /// The tissue images of the global `uns`.
    images: Vec<ImageLibrary>,
    left_out: Vec<String>,
}

impl<'a> Joint<'a> {
    fn read(file: &'a InputFile) -> Result<Self, CytoplexError> {
        let mut ordered = Vec::new();
        let cells = read_dataframe(
            file,
            "obs",
            TableAxis::Cells,
            IdSource::Index,
            None,
            &mut ordered,
        )?;
        let mut joint = Self {
            file,
            ids: ids(file, "obs", &cells)?,
            cells,
            ordered,
            images: Vec::new(),
            left_out: Vec::new(),
        };
        if let Some(values) = read_id_column(file)? {
            joint.report_id_column("obs", &values, &joint.ids.clone())?;
        }
        Ok(joint)
    }

    /// Whether cells share an ID; with `suffix` they are given their own.
    ///
    /// # Errors
    /// Without `suffix`, `CP-E101` if some do; `CP-E111` for null or empty IDs.
    fn make_ids_unique(&mut self, suffix: bool) -> Result<bool, CytoplexError> {
        if suffix {
            suffix_ids(&mut self.cells, TableAxis::Cells)?;
        }
        let only_ids = self
            .cells
            .select([TableAxis::Cells.id_column()])
            .map_err(|error| self.file.read_error("obs", error))?;
        check_table(TableAxis::Cells, &only_ids, PlainStrings::Allowed)?;
        let mut seen = HashSet::new();
        Ok(!self.ids.iter().flatten().all(|id| seen.insert(id)))
    }

    /// The row in the global `obs` of each cell of modality `name`, whose table `cells` gets the
    /// IDs of those rows. Cells are matched by ID, or, if some share one (`repeated`), as the
    /// file's `obsmap` says.
    ///
    /// # Errors
    /// `CP-E121` if a cell has no row, `obsmap` does not say which, or the modality alone
    /// repeats an ID; `CP-E111` for null or empty IDs.
    fn match_cells(
        &self,
        name: &str,
        cells: &mut DataFrame,
        repeated: bool,
    ) -> Result<Vec<IdxSize>, CytoplexError> {
        let file = self.file;
        let own = ids(file, &format!("mod/{name}/obs"), cells)?;
        let out_of_line = |id: &str, problem: &str| CytoplexError::InvalidInput {
            path: file.label(&format!("mod/{name}/obs")),
            location: format!("cell '{id}'"),
            problem: problem.to_owned(),
            advice: "bring them in line in mudata, with mdata.update(), and save the file again"
                .to_owned(),
        };
        if repeated {
            let rows = self.mapped_rows(name, &own)?;
            let unique = Column::take_materialized_series(self.cells.columns()[0].clone())
                .take(&IdxCa::from_slice("rows".into(), &rows))
                .map_err(|error| file.read_error("obs", error))?;
            cells
                .replace_column(0, unique.into())
                .map_err(|error| file.read_error("obs", error))?;
            return Ok(rows);
        }
        // The global `obs` repeats none, so `mudata` did not write these two together.
        if let Err(error) = check_ids_of(file, cells) {
            return Err(match error {
                CytoplexError::DuplicateIds { ids, .. } => out_of_line(
                    &ids[0],
                    "the modality has several cells of this ID, the global obs of the file one",
                ),
                other => other,
            });
        }
        let known: HashMap<&str, IdxSize> = self
            .ids
            .iter()
            .flatten()
            .map(String::as_str)
            .zip(0..)
            .collect();
        own.iter()
            .flatten()
            .map(|id| {
                known
                    .get(id.as_str())
                    .copied()
                    .ok_or_else(|| out_of_line(id, "the global obs of the file lacks this cell"))
            })
            .collect()
    }

    /// The rows `obsmap/<name>` gives the cells of modality `name`, whose IDs are `own`: it
    /// holds, for each cell of the whole, its position in the modality from 1, or 0.
    fn mapped_rows(
        &self,
        name: &str,
        own: &[Option<String>],
    ) -> Result<Vec<IdxSize>, CytoplexError> {
        let member = format!("obsmap/{name}");
        let wrong = |problem: &str| CytoplexError::InvalidInput {
            path: self.file.label(&member),
            location: "the whole array".to_owned(),
            problem: format!("cells share an ID, and {problem}"),
            advice: "give every cell of every modality an ID of its own in mudata, build the \
                     MuData from the modalities again and save it"
                .to_owned(),
        };
        let array = self
            .file
            .find_array(&member)?
            .ok_or_else(|| wrong("the file has no obsmap to tell them apart"))?;
        let positions = match array.shape()[..] {
            [_] => read_all::<i64>(self.file, &member, &array)?,
            [_, 1] => {
                let whole = 0..array.size() as usize;
                read_rows(self.file, &member, &array, false, whole, 1)?
                    .into_iter()
                    .map(|position| position as i64)
                    .collect()
            }
            _ => return Err(wrong("obsmap is not one number per cell")),
        };
        let disagrees = || wrong("obsmap does not match the cells of the modality");
        if positions.len() != self.ids.len() {
            return Err(disagrees());
        }
        let mut rows: Vec<Option<IdxSize>> = vec![None; own.len()];
        for (row, position) in (0..).zip(positions) {
            if position == 0 {
                continue;
            }
            let at = usize::try_from(position - 1).map_err(|_| disagrees())?;
            let slot = rows.get_mut(at).ok_or_else(disagrees)?;
            if slot.is_some() || own[at] != self.ids[row as usize] {
                return Err(disagrees());
            }
            *slot = Some(row);
        }
        rows.into_iter()
            .map(|row| row.ok_or_else(disagrees))
            .collect()
    }

    /// The `obs` column of modality `name` named like the ID column, named as left out unless it
    /// repeats the index.
    fn id_column(&mut self, view: &InputFile, name: &str) -> Result<Option<Series>, CytoplexError> {
        let found = read_id_column(view)?;
        if let Some(values) = &found {
            let index = index_values(view, "obs")?;
            self.report_id_column(&format!("mod/{name}/obs"), values, &index)?;
        }
        Ok(found)
    }

    fn report_id_column(
        &mut self,
        table: &str,
        values: &Series,
        index: &[Option<String>],
    ) -> Result<(), CytoplexError> {
        let id_column = TableAxis::Cells.id_column();
        let member = format!("{table}/{id_column}");
        let index = Series::new(id_column.into(), index);
        let differ = differences(values, &index).map_err(|e| self.file.read_error(&member, e))?;
        if differ > 0 {
            self.left_out.push(format!(
                "{member} (the index gives the cell IDs of a MuData, and no other column can \
                 have this name)"
            ));
        }
        Ok(())
    }

    /// Take the columns named `<modality>:<column>` out of the global `obs`. One whose modality
    /// has the column with the same values is a copy and goes; one whose modality lacks the
    /// column is moved there; one with other values is left out, the modality's stays.
    fn take_modality_columns(
        &mut self,
        modalities: &mut [Modality<'_>],
    ) -> Result<(), CytoplexError> {
        let file = self.file;
        let id_name = TableAxis::Cells.id_column();
        let names: Vec<String> = (self.cells.columns().iter().skip(1))
            .map(|column| column.name().to_string())
            .collect();
        for global in names {
            let Some((modality, own)) = split_name(&global, modalities) else {
                continue;
            };
            let Modality {
                name,
                import,
                id_column,
                rows,
            } = &mut modalities[modality];
            let failed = |error: PolarsError| file.read_error(&format!("obs/{global}"), error);
            let values = self
                .cells
                .drop_in_place(&global)
                .map_err(failed)?
                .take_materialized_series();
            let is_ordered = take_ordered(&mut self.ordered, &global);
            let part = values
                .take(&IdxCa::from_slice("rows".into(), rows))
                .map_err(failed)?;
            // Values of cells the modality does not have.
            let outside = (values.len() - values.null_count()) - (part.len() - part.null_count());
            let ids;
            let existing = if own == id_name {
                ids = match id_column {
                    Some(values) => values.clone(),
                    None => import.cells.columns()[0].clone().take_materialized_series(),
                };
                Some(&ids)
            } else {
                match import.cells.column(&own) {
                    Ok(column) => {
                        ids = column.clone().take_materialized_series();
                        Some(&ids)
                    }
                    Err(_) => None,
                }
            };
            if let Some(existing) = existing {
                let differ = differences(&part, existing).map_err(failed)? + outside;
                if differ > 0 {
                    self.left_out.push(format!(
                        "obs/{global} (it differs from column '{own}' of modality '{name}' in \
                         {differ} cells; that one is kept)"
                    ));
                }
                continue;
            }
            if outside > 0 {
                self.left_out.push(format!(
                    "obs/{global} of {outside} cells (the column was moved to modality '{name}', \
                     which does not have them)"
                ));
            }
            if is_ordered {
                import.ordered.push((TableAxis::Cells, own.clone()));
            }
            import
                .cells
                .with_column(part.with_name(own.as_str().into()).into())
                .map_err(failed)?;
        }
        Ok(())
    }

    /// Name what the file holds for the features of all modalities together and is no copy of
    /// what a modality has: the joint level has no features.
    fn report_features(&mut self, modalities: &[Modality<'_>]) -> Result<(), CytoplexError> {
        const NO_FEATURES: &str = "features belong to a modality";
        match self.global_feature_columns(modalities) {
            Ok(columns) => {
                for column in columns {
                    self.left_out.push(format!("var/{column} ({NO_FEATURES})"));
                }
            }
            // It would not be stored, so what cannot be read of it stops nothing.
            Err(
                CytoplexError::UnsupportedInput { problem, .. }
                | CytoplexError::InvalidInput { problem, .. },
            ) => self.left_out.push(format!("var ({problem})")),
            Err(error) => return Err(error),
        }
        for group in ["varm", "varp"] {
            if self.file.find_group(group)?.is_none() {
                continue;
            }
            for name in self.file.member_names(group)? {
                let member = format!("{group}/{name}");
                let is_mask = group == "varm"
                    && modalities.iter().any(|modality| modality.name == name)
                    && (self.file.find_array(&member)?).is_some_and(|array| array.is_boolean());
                if !is_mask {
                    self.left_out.push(format!("{member} ({NO_FEATURES})"));
                }
            }
        }
        if self.file.find_group("uns")?.is_some() && !self.file.member_names("uns")?.is_empty() {
            let mut keys = self.file.member_names("uns")?;
            keys.retain(|key| key != "spatial");
            if !keys.is_empty() {
                let keys = keys.join(", ");
                self.left_out
                    .push(format!("uns (unstructured data is not stored: {keys})"));
            }
        }
        // Images of all modalities together, as the joint coordinates are.
        let images = plan_images(self.file)?;
        self.images = images.libraries;
        self.left_out.extend(images.left_out);
        Ok(())
    }

    /// The columns of the global `var` that are not copies of the modalities'.
    fn global_feature_columns(
        &self,
        modalities: &[Modality<'_>],
    ) -> Result<Vec<String>, CytoplexError> {
        let file = self.file;
        if file.find_group("var")?.is_none() {
            return Ok(Vec::new());
        }
        let table = read_dataframe(
            file,
            "var",
            TableAxis::Features,
            IdSource::Index,
            None,
            &mut Vec::new(),
        )?;
        let id_name = TableAxis::Features.id_column();
        let mut columns: Vec<Series> = (table.columns().iter().skip(1))
            .map(|column| column.clone().take_materialized_series())
            .collect();
        let group = file.group("var", ACCEPTED)?;
        if attr_strings(&group, "column-order").is_some_and(|names| names.contains(&id_name.into()))
        {
            columns.push(column(file, &format!("var/{id_name}"), id_name)?.0);
        }
        if columns.is_empty() {
            return Ok(Vec::new());
        }
        // The global table is the modalities' one below the other. If it is not (a file changed
        // by hand), no column can be told to be a copy.
        let mut index = Vec::with_capacity(table.height());
        let mut parts: Vec<Range<usize>> = Vec::with_capacity(modalities.len());
        for Modality { name, .. } in modalities {
            let start = index.len();
            index.append(&mut index_values(file, &format!("mod/{name}/var"))?);
            parts.push(start..index.len());
        }
        let aligned = index == ids(file, "var", &table)?;
        let mut kept = Vec::new();
        for values in columns {
            let name = values.name().to_string();
            let is_copy = aligned
                && copied_from(&values, &name, modalities, &parts)
                    .map_err(|error| file.read_error(&format!("var/{name}"), error))?;
            if !is_copy {
                kept.push(name);
            }
        }
        Ok(kept)
    }

    /// The global `obsm` and `obsp`, without the true/false column `obsm` holds for each modality:
    /// it says which cells the modality has.
    ///
    /// # Errors
    /// As [`plan_members_of`].
    fn members(
        &mut self,
        modalities: &[Modality<'_>],
    ) -> Result<Vec<ImportMember<'a>>, CytoplexError> {
        let n_cells = self.cells.height();
        let mut skipped = Vec::new();
        for Modality { name, rows, .. } in modalities {
            let member = format!("obsm/{name}");
            if !self.file.exists("obsm") || !self.file.exists(&member) {
                continue;
            }
            let Some(array) = self.file.find_array(&member)? else {
                continue;
            };
            let shape = array.shape();
            let one_each = shape == [n_cells as u64] || shape == [n_cells as u64, 1];
            if !array.is_boolean() || !one_each {
                continue;
            }
            let stored = if shape.len() == 1 {
                read_all::<bool>(self.file, &member, &array)?
            } else {
                read_rows(self.file, &member, &array, true, 0..n_cells, 1)?
                    .into_iter()
                    .map(|value| value != 0.0)
                    .collect()
            };
            let mut present = vec![false; n_cells];
            for &row in rows {
                present[row as usize] = true;
            }
            if stored != present {
                self.left_out.push(format!(
                    "{member} (it marks other cells than modality '{name}' has)"
                ));
            }
            skipped.push(member);
        }
        let groups = ["obsm", "obsp"];
        let MemberPlan { members, left_out } =
            plan_members_of(self.file, n_cells as u64, 0, &groups, &skipped)?;
        self.left_out.extend(left_out);
        Ok(members)
    }
}

/// The IDs of `cells`, a table read from `member`.
fn ids(
    file: &InputFile,
    member: &str,
    table: &DataFrame,
) -> Result<Vec<Option<String>>, CytoplexError> {
    let column = table.columns()[0]
        .str()
        .map_err(|error| file.read_error(member, error))?;
    Ok(column.iter().map(|id| id.map(str::to_owned)).collect())
}

/// Check the IDs of `cells` alone.
fn check_ids_of(file: &InputFile, cells: &DataFrame) -> Result<(), CytoplexError> {
    let only_ids = cells
        .select([TableAxis::Cells.id_column()])
        .map_err(|error| file.read_error("obs", error))?;
    check_table(TableAxis::Cells, &only_ids, PlainStrings::Allowed)
}

/// The column of `obs` with the ID column's name, if there is one: with [`IdSource::Index`] the
/// table is read without it.
fn read_id_column(file: &InputFile) -> Result<Option<Series>, CytoplexError> {
    let name = TableAxis::Cells.id_column();
    let group = file.group("obs", ACCEPTED)?;
    let listed = attr_strings(&group, "column-order").unwrap_or_default();
    if !listed.iter().any(|column| column == name) {
        return Ok(None);
    }
    Ok(Some(column(file, &format!("obs/{name}"), name)?.0))
}

/// The modality that `<modality>:<column>` names, by position, and the column.
fn split_name(name: &str, modalities: &[Modality<'_>]) -> Option<(usize, String)> {
    let (prefix, own) = name.split_once(':')?;
    let modality = modalities.iter().position(|known| known.name == prefix)?;
    (!own.is_empty()).then(|| (modality, own.to_owned()))
}

/// Remove `column` from the ordered columns; whether it was there.
fn take_ordered(ordered: &mut Vec<(TableAxis, String)>, column: &str) -> bool {
    let before = ordered.len();
    ordered.retain(|(_, name)| name != column);
    ordered.len() < before
}

/// Whether `values`, a column of the global `var`, repeats what the modalities have, each at its
/// `parts`: `<modality>:<column>` one's column, a plain name that of all that have it. Features of
/// the others are null.
fn copied_from(
    values: &Series,
    name: &str,
    modalities: &[Modality<'_>],
    parts: &[Range<usize>],
) -> Result<bool, PolarsError> {
    let (only, own) = match split_name(name, modalities) {
        Some((modality, own)) => (Some(modality), own),
        None => (None, name.to_owned()),
    };
    let mut found = false;
    for (position, (modality, part)) in modalities.iter().zip(parts).enumerate() {
        let values = values.slice(part.start as i64, part.len());
        let column = match only {
            Some(only) if only != position => None,
            _ => modality.import.features.column(&own).ok(),
        };
        let same = match column {
            Some(column) => {
                found = true;
                differences(&values, &column.clone().take_materialized_series())? == 0
            }
            None => values.null_count() == values.len(),
        };
        if !same {
            return Ok(false);
        }
    }
    Ok(found)
}

/// In how many rows `left` and `right`, of one length, hold other values. Null equals null; text
/// is compared as text, numbers and booleans by value whatever their type. A number the common
/// type cannot hold (above `i64`) becomes null there, so it differs from any other.
fn differences(left: &Series, right: &Series) -> Result<usize, PolarsError> {
    let is_text = |series: &Series| matches!(series.dtype(), DataType::String | DataType::Enum(..));
    let common = match (is_text(left), is_text(right)) {
        (true, true) => DataType::String,
        (false, false) if left.dtype() == right.dtype() => left.dtype().clone(),
        (false, false) if left.dtype().is_float() || right.dtype().is_float() => DataType::Float64,
        (false, false) => DataType::Int64,
        // Text and numbers share no value but null.
        _ => {
            let missing = left.is_null() & right.is_null();
            return Ok(left.len() - missing.sum().unwrap_or(0) as usize);
        }
    };
    let (left, right) = (left.cast(&common)?, right.cast(&common)?);
    let differ = left.not_equal_missing(&right)?;
    Ok(differ.sum().unwrap_or(0) as usize)
}
