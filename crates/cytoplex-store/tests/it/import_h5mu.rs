//! `convert` of a MuData file (issue 58). The files are written here with the HDF5 library, as
//! `mudata` lays them out; `tests/test_convert_h5mu.py` does the same with `mudata` itself.
//!
//! Each modality must hold exactly what `convert` gives for the same AnnData in an `.h5ad` file,
//! whatever the block size, the budget and the layout; the global `obs`, `obsm` and `obsp` are
//! the joint level; copies of columns are dropped and others moved, with nothing lost unseen;
//! and what a store cannot be made of is refused, with nothing written.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use cytoplex_error::CytoplexError;
use cytoplex_store::{
    AtlasSource, ConcatOptions, ConvertOptions, MultimodalStore, OnDuplicateIds, StoreLayout,
    TableAxis, Tiling, concat, convert, modality_path, read_embedding, read_graph, read_layer,
    read_store_file, read_table,
};
use hdf5_metno::types::VarLenUnicode;
use hdf5_metno::{Dataset, File, FileBuilder, Group, H5Type, Location, OpenMode};
use polars::prelude::{AnyValue, DataFrame};
use serde_json::Value;

/// Files without HDF5's lock: a program another test starts meanwhile would inherit it, and the
/// import could not open the file (memory/hdf5_lock_leaks_into_children.md).
fn unlocked() -> FileBuilder {
    let mut builder = File::with_options();
    builder.with_fapl(|properties| properties.file_locking(false));
    builder
}

fn text(value: &str) -> VarLenUnicode {
    value.parse().unwrap()
}

fn encoded(location: &Location, kind: &str, version: &str) {
    for (name, value) in [("encoding-type", kind), ("encoding-version", version)] {
        attribute(location, name, value);
    }
}

fn attribute(location: &Location, name: &str, value: &str) {
    let attribute = location.new_attr::<VarLenUnicode>().create(name).unwrap();
    attribute.write_scalar(&text(value)).unwrap();
}

fn list_attribute(location: &Location, name: &str, values: &[&str]) {
    let values: Vec<VarLenUnicode> = values.iter().map(|value| text(value)).collect();
    let attribute = location.new_attr::<VarLenUnicode>().shape(values.len());
    attribute.create(name).unwrap().write_raw(&values).unwrap();
}

fn array<T: H5Type>(group: &Group, name: &str, shape: &[usize], values: &[T]) -> Dataset {
    let dataset = group.new_dataset::<T>().shape(shape).create(name).unwrap();
    dataset.write_raw(values).unwrap();
    encoded(&dataset, "array", "0.2.0");
    dataset
}

fn strings(group: &Group, name: &str, values: &[&str]) {
    let values: Vec<VarLenUnicode> = values.iter().map(|value| text(value)).collect();
    let dataset = group.new_dataset::<VarLenUnicode>().shape(values.len());
    let dataset = dataset.create(name).unwrap();
    dataset.write_raw(&values).unwrap();
    encoded(&dataset, "string-array", "0.2.0");
}

/// A column of a dataframe.
#[derive(Clone)]
enum Values {
    /// `NaN` is missing.
    Float(Vec<f64>),
    /// Nullable integers, as `mudata` copies them.
    Integer(Vec<Option<i64>>),
    Text(Vec<&'static str>),
    /// Codes into the ordered categories `low` and `high`.
    Ordered(Vec<i8>),
}

type Columns = Vec<(&'static str, Values)>;

fn dataframe(parent: &Group, name: &str, index: &[&str], columns: &Columns) {
    let group = parent.create_group(name).unwrap();
    encoded(&group, "dataframe", "0.2.0");
    attribute(&group, "_index", "_index");
    let names: Vec<&str> = columns.iter().map(|(name, _)| *name).collect();
    list_attribute(&group, "column-order", &names);
    strings(&group, "_index", index);
    for (name, values) in columns {
        match values {
            Values::Float(values) => {
                array(&group, name, &[values.len()], values);
            }
            Values::Integer(values) => {
                let nullable = group.create_group(name).unwrap();
                encoded(&nullable, "nullable-integer", "0.1.0");
                let numbers: Vec<i64> = values.iter().map(|value| value.unwrap_or(0)).collect();
                let mask: Vec<bool> = values.iter().map(Option::is_none).collect();
                array(&nullable, "values", &[numbers.len()], &numbers);
                array(&nullable, "mask", &[mask.len()], &mask);
            }
            Values::Text(values) => strings(&group, name, values),
            Values::Ordered(codes) => {
                let category = group.create_group(name).unwrap();
                encoded(&category, "categorical", "0.2.0");
                let ordered = category.new_attr::<bool>().create("ordered").unwrap();
                ordered.write_scalar(&true).unwrap();
                strings(&category, "categories", &["low", "high"]);
                array(&category, "codes", &[codes.len()], codes);
            }
        }
    }
}

fn dict(parent: &Group, name: &str) -> Group {
    let group = parent.create_group(name).unwrap();
    encoded(&group, "dict", "0.1.0");
    group
}

/// A sparse matrix group; `n` rows (columns, for `csc_matrix`) with `per` entries each.
fn sparse(
    parent: &Group,
    name: &str,
    kind: &str,
    shape: [usize; 2],
    entry: &dyn Fn(usize, usize) -> f32,
) {
    let group = parent.create_group(name).unwrap();
    encoded(&group, kind, "0.1.0");
    let attribute = group.new_attr::<i64>().shape(2).create("shape").unwrap();
    attribute
        .write_raw(&[shape[0] as i64, shape[1] as i64])
        .unwrap();
    let by_row = kind == "csr_matrix";
    let (outer, inner) = if by_row {
        (shape[0], shape[1])
    } else {
        (shape[1], shape[0])
    };
    let (mut indptr, mut indices, mut data) = (vec![0_i64], Vec::new(), Vec::new());
    for major in 0..outer {
        for minor in 0..inner {
            let value = if by_row {
                entry(major, minor)
            } else {
                entry(minor, major)
            };
            if value != 0.0 {
                indices.push(minor as i64);
                data.push(value);
            }
        }
        indptr.push(indices.len() as i64);
    }
    array(&group, "indptr", &[indptr.len()], &indptr);
    array(&group, "indices", &[indices.len()], &indices);
    array(&group, "data", &[data.len()], &data);
}

/// What one AnnData of a test file holds.
#[derive(Clone)]
struct Modality {
    name: &'static str,
    /// The numbers of its cells.
    cells: Vec<&'static str>,
    n_features: usize,
    obs: Columns,
    matrix: &'static str,
    raw: bool,
}

/// Three quarters of the entries are 0; no two are equal.
fn value(cell: usize, feature: usize) -> f32 {
    if (cell * 5 + feature * 3).is_multiple_of(4) {
        (cell * 100 + feature) as f32 + 0.5
    } else {
        0.0
    }
}

fn write_anndata(group: &Group, modality: &Modality) {
    let (n_cells, n_features) = (modality.cells.len(), modality.n_features);
    encoded(group, "anndata", "0.1.0");
    dataframe(group, "obs", &modality.cells, &modality.obs);
    let ids: Vec<String> = (0..n_features)
        .map(|feature| format!("{}{feature}", modality.name))
        .collect();
    let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
    let numbers = (0..n_features).map(|feature| feature as f64).collect();
    dataframe(
        group,
        "var",
        &ids,
        &vec![("number", Values::Float(numbers))],
    );
    let shape = [n_cells, n_features];
    sparse(group, "X", modality.matrix, shape, &value);
    let layers = dict(group, "layers");
    sparse(&layers, "twice", "csr_matrix", shape, &|cell, feature| {
        value(cell, feature) * 2.0
    });
    let embedding: Vec<f64> = (0..n_cells * 2).map(|at| at as f64 / 4.0).collect();
    array(&dict(group, "obsm"), "X_pca", &[n_cells, 2], &embedding);
    array(
        &dict(group, "varm"),
        "PCs",
        &[n_features, 1],
        &vec![0.5_f32; n_features],
    );
    sparse(
        &dict(group, "obsp"),
        "distances",
        "csr_matrix",
        [n_cells, n_cells],
        &|row, column| (row + column) as f32,
    );
    if modality.raw {
        let raw = group.create_group("raw").unwrap();
        encoded(&raw, "raw", "0.1.0");
        dataframe(&raw, "var", &ids, &Vec::new());
        sparse(&raw, "X", "csr_matrix", shape, &|cell, feature| {
            value(cell, feature) + 1.0
        });
    }
}

/// Everything of a test file; [`Input::write`] writes it.
#[derive(Clone)]
struct Input {
    modalities: Vec<Modality>,
    /// The cells of the whole, in their order.
    cells: Vec<&'static str>,
    obs: Columns,
    header: bool,
    encoding: Option<&'static str>,
    axis: Option<i64>,
    order: Option<Vec<&'static str>>,
    obsmap: bool,
}

/// RNA in cells a to f and proteins in five cells, in another order and one of them new. The
/// order of the whole is neither's.
fn input() -> Input {
    Input {
        modalities: vec![
            Modality {
                name: "rna",
                cells: vec!["a", "b", "c", "d", "e", "f"],
                n_features: 7,
                obs: vec![
                    ("n_genes", Values::Integer((0..6).map(Some).collect())),
                    ("batch", Values::Text(vec!["x", "y", "x", "y", "x", "y"])),
                ],
                matrix: "csr_matrix",
                raw: true,
            },
            Modality {
                name: "adt",
                cells: vec!["d", "z", "b", "a", "c"],
                n_features: 3,
                obs: vec![("batch", Values::Text(vec!["p", "q", "p", "q", "p"]))],
                matrix: "csc_matrix",
                raw: false,
            },
        ],
        cells: vec!["z", "f", "e", "d", "c", "b", "a"],
        obs: vec![
            (
                "donor",
                Values::Text(vec!["1", "1", "2", "2", "3", "3", "3"]),
            ),
            // A copy: missing where RNA lacks the cell.
            (
                "rna:n_genes",
                Values::Integer(vec![
                    None,
                    Some(5),
                    Some(4),
                    Some(3),
                    Some(2),
                    Some(1),
                    Some(0),
                ]),
            ),
            // Not in the modality.
            ("adt:state", Values::Ordered(vec![0, -1, -1, 1, 0, -1, 1])),
        ],
        header: true,
        encoding: Some("mudata"),
        axis: Some(0),
        order: Some(vec!["rna", "adt"]),
        obsmap: true,
    }
}

impl Input {
    fn write(&self, folder: &Path, name: &str) -> PathBuf {
        let path = folder.join(name);
        let mut builder = unlocked();
        if self.header {
            builder.with_fcpl(|properties| properties.userblock(512));
        }
        let file = builder.create(&path).unwrap();
        if let Some(encoding) = self.encoding {
            encoded(&file, encoding, "0.1.0");
        }
        if let Some(axis) = self.axis {
            let attribute = file.new_attr::<i64>().create("axis").unwrap();
            attribute.write_scalar(&axis).unwrap();
        }
        let n_cells = self.cells.len();
        dataframe(&file, "obs", &self.cells, &self.obs);
        let joint: Vec<f32> = (0..n_cells * 3).map(|at| at as f32).collect();
        let obsm = dict(&file, "obsm");
        array(&obsm, "X_joint", &[n_cells, 3], &joint);
        let obsp = dict(&file, "obsp");
        sparse(
            &obsp,
            "wnn",
            "csr_matrix",
            [n_cells, n_cells],
            &|row, column| (row * 10 + column) as f32,
        );
        let maps = dict(&file, "obsmap");
        let mods = file.create_group("mod").unwrap();
        if let Some(order) = &self.order {
            list_attribute(&mods, "mod-order", order);
        }
        for modality in &self.modalities {
            write_anndata(&mods.create_group(modality.name).unwrap(), modality);
            // The n-th cell with an ID is the n-th with it in the modality.
            let mut free: Vec<Option<&str>> = modality.cells.iter().copied().map(Some).collect();
            let map: Vec<u32> = (self.cells.iter())
                .map(
                    |cell| match free.iter().position(|own| *own == Some(*cell)) {
                        Some(position) => {
                            free[position] = None;
                            position as u32 + 1
                        }
                        None => 0,
                    },
                )
                .collect();
            let present: Vec<bool> = map.iter().map(|&position| position > 0).collect();
            array(&obsm, modality.name, &[n_cells, 1], &present);
            if self.obsmap {
                array(&maps, modality.name, &[n_cells], &map);
            }
        }
        drop((obsm, obsp, maps, mods));
        file.close().unwrap();
        if self.header {
            use std::io::Write;
            let mut file = std::fs::File::options().write(true).open(&path).unwrap();
            file.write_all(b"MuData (format-version=0.1.0;creator=mudata)")
                .unwrap();
        }
        path
    }

    /// The modality at `position` as an `.h5ad` file of its own.
    fn write_h5ad(&self, folder: &Path, position: usize) -> PathBuf {
        let modality = &self.modalities[position];
        let path = folder.join(format!("{}.h5ad", modality.name));
        let file = unlocked().create(&path).unwrap();
        write_anndata(&file, modality);
        path
    }
}

fn refused(input: &Input, options: &ConvertOptions) -> (String, String) {
    let folder = tempfile::tempdir().unwrap();
    let source = input.write(folder.path(), "in.h5mu");
    let error = convert(&source, &folder.path().join("out.cpx"), options).unwrap_err();
    let left = std::fs::read_dir(folder.path()).unwrap().count();
    assert_eq!(left, 1, "only the input: {error}");
    (error.code().to_owned(), error.to_string())
}

fn cells(store: &Path) -> DataFrame {
    read_table(store, TableAxis::Cells).unwrap()
}

fn names(frame: &DataFrame) -> Vec<&str> {
    let columns = frame.columns().iter();
    columns.map(|column| column.name().as_str()).collect()
}

fn texts(frame: &DataFrame, column: &str) -> Vec<Option<String>> {
    let column = frame.column(column).unwrap();
    (0..column.len())
        .map(|row| match column.get(row).unwrap() {
            AnyValue::Null => None,
            AnyValue::String(text) => Some(text.to_owned()),
            other => Some(other.str_value().into_owned()),
        })
        .collect()
}

fn some(values: &[&str]) -> Vec<Option<String>> {
    values
        .iter()
        .map(|value| Some((*value).to_owned()))
        .collect()
}

fn json(store: &Path, name: &str) -> Value {
    serde_json::from_slice(&read_store_file(store, name).unwrap()).unwrap()
}

/// The members of a store but for its provenance, which names the input.
fn assert_same_store(left: &Path, right: &Path, name: &str) {
    assert_eq!(
        json(left, "schema.json"),
        json(right, "schema.json"),
        "{name}"
    );
    for axis in [TableAxis::Cells, TableAxis::Features] {
        let (left, right) = (read_table(left, axis), read_table(right, axis));
        assert!(left.unwrap().equals_missing(&right.unwrap()), "{name}");
    }
    let schema = cytoplex_store::read_atlas_schema(left).unwrap();
    assert!(schema.layers.len() >= 2);
    for layer in &schema.layers {
        let of = |store| {
            let (cells, features) = (schema.n_cells, schema.n_features);
            read_layer::<f32>(store, &layer.name, cells, features, schema.tiling).unwrap()
        };
        assert_eq!(of(left), of(right), "{name} {}", layer.name);
    }
    assert_eq!((schema.embeddings.len(), schema.graphs.len()), (2, 1));
    for embedding in &schema.embeddings {
        let of = |store| format!("{:?}", read_embedding(store, &embedding.name).unwrap());
        assert_eq!(of(left), of(right), "{name}");
    }
    let of = |store| format!("{:?}", read_graph(store, "distances").unwrap());
    assert_eq!(of(left), of(right), "{name}");
}

#[test]
fn each_modality_is_what_its_h5ad_file_gives() {
    let folder = tempfile::tempdir().unwrap();
    let mut input = input();
    // Without columns to move, both tables are the files' own.
    input.obs.truncate(2);
    let source = input.write(folder.path(), "in.h5mu");
    let settings = [(1, 1), (2, 40), (100, 1 << 20)];
    for (number, (block, budget)) in settings.into_iter().enumerate() {
        for layout in [StoreLayout::File, StoreLayout::Folder] {
            let options = ConvertOptions {
                tiling: Tiling {
                    cell_block_size: block,
                    feature_block_size: 2,
                },
                memory_budget_bytes: budget,
                layout,
                ..ConvertOptions::default()
            };
            let target = folder.path().join(format!("{number}-{layout:?}.cpx"));
            assert!(convert(&source, &target, &options).unwrap().is_empty());
            let store = MultimodalStore::open(&target).unwrap();
            let names: Vec<&str> = store.modalities().iter().map(|m| m.name.as_str()).collect();
            assert_eq!(
                names,
                ["rna", "adt"],
                "the file's order, not the alphabet's"
            );
            for (position, name) in names.iter().enumerate() {
                let alone = folder
                    .path()
                    .join(format!("{number}-{layout:?}-{name}.cpx"));
                convert(&input.write_h5ad(folder.path(), position), &alone, &options).unwrap();
                assert_same_store(&modality_path(&target, name), &alone, name);
            }
            // Rows of the whole: z f e d c b a.
            assert_eq!(store.cell_rows("rna").unwrap(), [6, 5, 4, 3, 2, 1]);
            assert_eq!(store.cell_rows("adt").unwrap(), [3, 0, 5, 6, 4]);
        }
    }
}

#[test]
fn the_global_parts_are_the_joint_level() {
    let folder = tempfile::tempdir().unwrap();
    let source = input().write(folder.path(), "in.h5mu");
    let target = folder.path().join("out.cpx");
    let left_out = convert(&source, &target, &ConvertOptions::default()).unwrap();
    // The state of cells a, c, d, z, all of which the proteins have.
    assert_eq!(left_out, Vec::<String>::new());

    let joint = cells(&target);
    assert_eq!(names(&joint), ["cell_id", "donor"]);
    assert_eq!(
        texts(&joint, "cell_id"),
        some(&["z", "f", "e", "d", "c", "b", "a"])
    );
    assert_eq!(
        texts(&joint, "donor"),
        some(&["1", "1", "2", "2", "3", "3", "3"])
    );
    let schema = json(&target, "schema.json");
    assert_eq!(schema["n_features"], 0);
    let members = |key: &str| -> Vec<String> {
        let members = schema[key].as_array().unwrap().iter();
        members
            .map(|member| member["name"].as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(members("embeddings"), ["X_joint"], "no true/false columns");
    assert_eq!(members("graphs"), ["wnn"]);
    let embedding = format!("{:?}", read_embedding(&target, "X_joint").unwrap().values);
    let expected: Vec<f32> = (0..21).map(|at| at as f32).collect();
    assert_eq!(embedding, format!("F32({expected:?})"));

    // The copy is gone and the other column moved, in the modality's order.
    let rna = cells(&modality_path(&target, "rna"));
    assert_eq!(names(&rna), ["cell_id", "n_genes", "batch"]);
    let proteins = modality_path(&target, "adt");
    let table = cells(&proteins);
    assert_eq!(names(&table), ["cell_id", "batch", "state"]);
    let expected: Vec<Option<String>> =
        [Some("high"), Some("low"), None, Some("high"), Some("low")]
            .map(|value| value.map(str::to_owned))
            .to_vec();
    assert_eq!(texts(&table, "state"), expected);
    let state = &json(&proteins, "schema.json")["cells"]["columns"][2];
    assert_eq!(state["name"], "state");
    assert!(state.to_string().contains(r#""ordered":true"#), "{state}");

    for (store, member) in [
        (target.clone(), Value::Null),
        (modality_path(&target, "rna"), "mod/rna".into()),
        (proteins, "mod/adt".into()),
    ] {
        let source = &json(&store, "provenance.json")["source"];
        assert_eq!(source["kind"], "h5mu");
        assert_eq!(source["member"], member);
        assert_eq!(source["sha256"].as_str().unwrap().len(), 64);
    }
}

#[test]
fn columns_that_disagree_are_named_and_the_modalitys_kept() {
    let folder = tempfile::tempdir().unwrap();
    let mut input = input();
    input.obs = vec![
        // One other value, and one for z, which RNA does not have.
        (
            "rna:n_genes",
            Values::Float(vec![9.0, 5.0, 4.0, 7.0, 2.0, 1.0, 0.0]),
        ),
        // Text where the modality has text of the same values, but for a missing one.
        (
            "adt:batch",
            Values::Text(vec!["q", "", "", "p", "p", "p", "q"]),
        ),
        (
            "adt:score",
            Values::Float(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, f64::NAN]),
        ),
    ];
    let source = input.write(folder.path(), "in.h5mu");
    let target = folder.path().join("out.cpx");
    let left_out = convert(&source, &target, &ConvertOptions::default()).unwrap();
    assert_eq!(
        left_out,
        [
            "obs/rna:n_genes (it differs from column 'n_genes' of modality 'rna' in 2 cells; that \
             one is kept)",
            // Empty text of the cells it lacks is no missing value.
            "obs/adt:batch (it differs from column 'batch' of modality 'adt' in 2 cells; that one \
             is kept)",
            "obs/adt:score of 2 cells (the column was moved to modality 'adt', which does not have \
             them)",
        ]
    );
    let rna = cells(&modality_path(&target, "rna"));
    assert_eq!(
        texts(&rna, "n_genes"),
        some(&["0", "1", "2", "3", "4", "5"])
    );
    let table = cells(&modality_path(&target, "adt"));
    let score = table.column("score").unwrap().f64().unwrap().to_vec();
    assert_eq!(score, [Some(4.0), Some(1.0), Some(6.0), None, Some(5.0)]);
    assert_eq!(names(&cells(&target)), ["cell_id"]);
}

#[test]
fn files_are_told_by_content_and_by_name() {
    let folder = tempfile::tempdir().unwrap();
    let options = ConvertOptions::default();
    let cases = [
        ("header.h5mu", true, Some("mudata")),
        ("no_header.h5mu", false, Some("MuData")),
        ("other_name.h5", false, Some("MuData")),
        ("wrong_name.h5ad", true, Some("mudata")),
        ("no_encoding.data", false, None),
    ];
    for (name, header, encoding) in cases {
        let mut input = input();
        (input.header, input.encoding) = (header, encoding);
        // As files of the first versions, which had neither.
        if encoding.is_none() {
            (input.axis, input.order) = (None, None);
        }
        let source = input.write(folder.path(), name);
        let target = folder.path().join(format!("{name}.cpx"));
        convert(&source, &target, &options).unwrap();
        let store = MultimodalStore::open(&target).unwrap();
        let first = &store.modalities()[0].name;
        assert_eq!(first, "rna");

        // Not scanned in place, and told how to go on.
        for error in [
            AtlasSource::scan_store(&source).unwrap_err(),
            AtlasSource::scan_h5ad(&source, Default::default()).unwrap_err(),
        ] {
            assert_eq!(error.code(), "CP-E120", "{name}");
            assert!(
                error.to_string().contains("not scanned in place"),
                "{error}"
            );
        }
        let joined = folder.path().join("joined.cpx");
        let error = concat(&[source], &joined, &ConcatOptions::default()).unwrap_err();
        assert_eq!(error.code(), "CP-E120");
        assert!(error.to_string().contains("a matrix for each modality"));
    }

    // An AnnData, and a file that is no HDF5, under the name of a MuData.
    let alone = input().write_h5ad(folder.path(), 0);
    let renamed = folder.path().join("rna.h5mu");
    std::fs::rename(alone, &renamed).unwrap();
    let error = convert(&renamed, &folder.path().join("a.cpx"), &options).unwrap_err();
    assert_eq!(error.code(), "CP-E120");
    assert!(error.to_string().contains("encoding-type 'anndata'"));
    std::fs::write(&renamed, b"MuData, but no more").unwrap();
    let error = convert(&renamed, &folder.path().join("a.cpx"), &options).unwrap_err();
    assert_eq!(error.code(), "CP-E120");
}

#[test]
fn what_no_store_can_be_made_of_is_refused() {
    let options = ConvertOptions::default();
    for (axis, part) in [
        (1, "share features"),
        (-1, "share both"),
        (2, "not 0, 1 or -1"),
    ] {
        let mut input = input();
        input.axis = Some(axis);
        let (code, message) = refused(&input, &options);
        assert_eq!(code, "CP-E120");
        assert!(message.contains(part), "{message}");
    }
    for (name, code) in [
        ("RNA+ADT", "CP-E102"),
        ("CON", "CP-E102"),
        ("RNA", "CP-E103"),
    ] {
        let mut input = input();
        input.modalities[1].name = name;
        let (found, message) = refused(&input, &options);
        assert_eq!(found, code, "{message}");
        assert!(message.contains(name), "{message}");
    }
    let mut no_modality = input();
    no_modality.modalities.clear();
    let (code, message) = refused(&no_modality, &options);
    assert_eq!(code, "CP-E120");
    assert!(message.contains("no modalities"), "{message}");

    // The proteins have a cell the whole lacks.
    let mut stale = input();
    stale.cells[0] = "y";
    let (code, message) = refused(&stale, &options);
    assert_eq!(code, "CP-E121");
    assert!(message.contains("cell 'z'"), "{message}");

    let modalities = Some(vec![("rna".to_owned(), "Gene Expression".to_owned())]);
    let split = ConvertOptions {
        modalities,
        ..options
    };
    let (code, message) = refused(&input(), &split);
    assert_eq!(code, "CP-E120");
    assert!(message.contains("names its modalities itself"), "{message}");
}

#[test]
fn a_mudata_in_a_mudata_is_refused() {
    let folder = tempfile::tempdir().unwrap();
    let source = input().write(folder.path(), "in.h5mu");
    let file = unlocked().open_as(&source, OpenMode::ReadWrite).unwrap();
    file.create_group("mod/rna/mod").unwrap();
    file.close().unwrap();
    let target = folder.path().join("out.cpx");
    let error = convert(&source, &target, &ConvertOptions::default()).unwrap_err();
    assert_eq!(error.code(), "CP-E120");
    assert!(error.to_string().contains("a MuData itself"), "{error}");
}

#[test]
fn one_modality_keeps_its_name() {
    let folder = tempfile::tempdir().unwrap();
    let mut input = input();
    input.modalities.truncate(1);
    input.obs.truncate(2);
    let source = input.write(folder.path(), "in.h5mu");
    let target = folder.path().join("out.cpx");
    assert!(
        convert(&source, &target, &ConvertOptions::default())
            .unwrap()
            .is_empty()
    );
    let store = MultimodalStore::open(&target).unwrap();
    assert_eq!(store.modalities().len(), 1);
    assert_eq!(store.modalities()[0].name, "rna");
    // Cell z, which no modality has, stays.
    assert_eq!(store.schema().n_cells, 7);
}

/// Two cells `a`, told apart by `obsmap` only.
fn repeated_cells() -> Input {
    let mut input = input();
    input.cells = vec!["z", "f", "a", "d", "c", "b", "a"];
    input.modalities[0].cells = vec!["a", "b", "c", "d", "a", "f"];
    input.obs = vec![(
        "rna:n_genes",
        Values::Integer(vec![
            None,
            Some(5),
            Some(0),
            Some(3),
            Some(2),
            Some(1),
            Some(4),
        ]),
    )];
    input
}

#[test]
fn repeated_cells_are_refused_or_told_apart_by_obsmap() {
    let suffix = ConvertOptions {
        on_duplicate_ids: OnDuplicateIds::Suffix,
        ..ConvertOptions::default()
    };
    let (code, message) = refused(&repeated_cells(), &ConvertOptions::default());
    assert_eq!(code, "CP-E101", "{message}");

    let folder = tempfile::tempdir().unwrap();
    let source = repeated_cells().write(folder.path(), "in.h5mu");
    let target = folder.path().join("out.cpx");
    assert_eq!(convert(&source, &target, &suffix).unwrap(), [""; 0]);
    assert_eq!(
        texts(&cells(&target), "cell_id"),
        some(&["z", "f", "a", "d", "c", "b", "a-1"])
    );
    assert_eq!(
        texts(&cells(&modality_path(&target, "rna")), "cell_id"),
        some(&["a", "b", "c", "d", "a-1", "f"])
    );
    assert_eq!(
        texts(&cells(&modality_path(&target, "adt")), "cell_id"),
        some(&["d", "z", "b", "a", "c"])
    );

    // Nothing says which is which.
    let mut unmapped = repeated_cells();
    unmapped.obsmap = false;
    let (code, message) = refused(&unmapped, &suffix);
    assert_eq!(code, "CP-E121");
    assert!(message.contains("no obsmap"), "{message}");
    // The modality alone repeats a cell: the file contradicts itself.
    let mut inside = input();
    inside.modalities[0].cells[4] = "a";
    for options in [&suffix, &ConvertOptions::default()] {
        let (code, message) = refused(&inside, options);
        assert_eq!(code, "CP-E121", "{message}");
    }
}

#[test]
fn a_column_named_cell_id_does_not_replace_the_index() {
    let folder = tempfile::tempdir().unwrap();
    let mut input = input();
    let other = Values::Text(vec!["1", "2", "3", "4", "5", "6"]);
    input.modalities[0].obs.push(("cell_id", other));
    let same = Values::Text(input.modalities[1].cells.clone());
    input.modalities[1].obs.push(("cell_id", same));
    input.obs = vec![(
        "rna:cell_id",
        Values::Text(vec!["", "6", "5", "4", "3", "2", "1"]),
    )];
    let source = input.write(folder.path(), "in.h5mu");
    let target = folder.path().join("out.cpx");
    let left_out = convert(&source, &target, &ConvertOptions::default()).unwrap();
    assert_eq!(left_out.len(), 2, "{left_out:?}");
    assert!(left_out[0].starts_with("mod/rna/obs/cell_id (the index gives"));
    assert!(
        left_out[1].starts_with("obs/rna:cell_id (it differs"),
        "{left_out:?}"
    );
    assert_eq!(
        texts(&cells(&modality_path(&target, "rna")), "cell_id"),
        some(&["a", "b", "c", "d", "e", "f"])
    );
}

#[test]
fn raw_layer_and_symbol_are_for_the_modalities_that_have_them() {
    let folder = tempfile::tempdir().unwrap();
    let source = input().write(folder.path(), "in.h5mu");
    let target = folder.path().join("out.cpx");
    let options = ConvertOptions {
        layer: Some("lognorm".to_owned()),
        raw_layer: Some("counts".to_owned()),
        ..ConvertOptions::default()
    };
    convert(&source, &target, &options).unwrap();
    let store = MultimodalStore::open(&target).unwrap();
    let layers = |at: usize| -> Vec<String> {
        let layers = store.modalities()[at].schema.layers.iter();
        layers.map(|layer| layer.name.clone()).collect()
    };
    assert_eq!(layers(0), ["counts", "lognorm", "twice"]);
    assert_eq!(layers(1), ["lognorm", "twice"]);

    let mut no_raw = input();
    no_raw.modalities[0].raw = false;
    let (code, message) = refused(&no_raw, &options);
    assert_eq!(code, "CP-E120");
    assert!(
        message.contains("no modality has a raw matrix"),
        "{message}"
    );
    let symbol = ConvertOptions {
        symbol: Some("gene_name".to_owned()),
        ..ConvertOptions::default()
    };
    let (code, message) = refused(&input(), &symbol);
    assert_eq!(code, "CP-E112");
    assert!(message.contains("any modality"), "{message}");
}

#[test]
fn a_matrix_that_fails_in_the_last_modality_leaves_the_old_store() {
    let folder = tempfile::tempdir().unwrap();
    let source = input().write(folder.path(), "in.h5mu");
    let target = folder.path().join("out.cpx");
    let options = ConvertOptions {
        layout: StoreLayout::File,
        ..ConvertOptions::default()
    };
    convert(&source, &target, &options).unwrap();
    let before = std::fs::read(&target).unwrap();
    let error = convert(&source, &target, &options).unwrap_err();
    assert_eq!(error.code(), "CP-E118");

    // An index out of range in the graph of the last modality, read after its matrix.
    let file = unlocked().open_as(&source, OpenMode::ReadWrite).unwrap();
    let indices = file.dataset("mod/adt/obsp/distances/indices").unwrap();
    indices.write_raw(&vec![99_i64; indices.size()]).unwrap();
    drop(indices);
    file.close().unwrap();
    let options = ConvertOptions {
        overwrite: true,
        ..options
    };
    let error: CytoplexError = convert(&source, &target, &options).unwrap_err();
    assert_eq!(error.code(), "CP-E121");
    assert!(
        error.to_string().contains("mod/adt/obsp/distances"),
        "{error}"
    );
    assert_eq!(std::fs::read(&target).unwrap(), before);
    assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 2);
}
