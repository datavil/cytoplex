//! `convert` with modalities (issue #55): each modality holds exactly its part of the plain
//! conversion, whatever the cell block size and the import budget and in both layouts, the
//! joint level has the cells, provenance names each part, and a refused or failed import
//! leaves nothing. Real 10x files and scanpy are compared in `tests/test_convert_modalities.py`.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use cytoplex_error::CytoplexError;
use cytoplex_store::{
    ConvertOptions, MultimodalStore, StoreLayout, TableAxis, Tiling, convert, read_atlas_schema,
    read_ids, read_layer, read_store_file,
};
use serde_json::Value;

const RNA: &str = "Gene Expression";
const PROTEIN: &str = "Antibody Capture";
/// Types that alternate, so positions within a modality differ from the input's.
const TYPES: [&str; 7] = [RNA, PROTEIN, RNA, RNA, PROTEIN, RNA, PROTEIN];
const N_CELLS: usize = 11;

/// The count of `feature` in `cell`: about half are 0, cell 4 has only proteins and cell 7
/// nothing.
fn count(cell: usize, feature: usize) -> u32 {
    let empty = cell == 7 || (cell == 4 && TYPES[feature] == RNA);
    if empty || (cell * 5 + feature * 3) % 4 < 2 {
        0
    } else {
        (cell * 10 + feature + 1) as u32
    }
}

/// A 10x folder of [`count`], its entries stored by feature, with `field` values.
fn write_input(folder: &Path, field: &str) -> PathBuf {
    let source = folder.join(format!("input-{field}"));
    std::fs::create_dir(&source).unwrap();
    let mut entries = Vec::new();
    for feature in 0..TYPES.len() {
        for cell in 0..N_CELLS {
            let value = count(cell, feature);
            if value != 0 {
                entries.push(format!("{} {} {value}\n", feature + 1, cell + 1));
            }
        }
    }
    let matrix = format!(
        "%%MatrixMarket matrix coordinate {field} general\n{} {N_CELLS} {}\n{}",
        TYPES.len(),
        entries.len(),
        entries.concat()
    );
    std::fs::write(source.join("matrix.mtx"), matrix).unwrap();
    let barcodes: String = (0..N_CELLS).map(|cell| format!("cell{cell}\n")).collect();
    std::fs::write(source.join("barcodes.tsv"), barcodes).unwrap();
    let features: String = TYPES
        .iter()
        .enumerate()
        .map(|(feature, kind)| format!("id{feature}\tname{feature}\t{kind}\n"))
        .collect();
    std::fs::write(source.join("features.tsv"), features).unwrap();
    source
}

/// Names and feature types, as a test writes them.
type Asked<'a> = &'a [(&'a str, &'a str)];

fn pairs(modalities: Asked<'_>) -> Option<Vec<(String, String)>> {
    let owned = |(name, kind): &(&str, &str)| ((*name).to_owned(), (*kind).to_owned());
    Some(modalities.iter().map(owned).collect())
}

fn options(cell_block_size: u64, memory_budget_bytes: u64) -> ConvertOptions {
    ConvertOptions {
        modalities: pairs(&[("protein", PROTEIN), ("rna", RNA)]),
        tiling: Tiling {
            cell_block_size,
            feature_block_size: 2,
        },
        memory_budget_bytes,
        ..ConvertOptions::default()
    }
}

fn refused(source: &Path, options: &ConvertOptions) -> CytoplexError {
    let folder = tempfile::tempdir().unwrap();
    let error = convert(source, &folder.path().join("out.cpx"), options).unwrap_err();
    assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 0);
    error
}

#[test]
fn each_modality_is_its_part_of_the_plain_conversion() {
    let folder = tempfile::tempdir().unwrap();
    for field in ["integer", "real"] {
        let source = write_input(folder.path(), field);
        for (number, (block, budget)) in [(1, 1), (3, 1), (4, 1 << 20), (100, 1 << 20)]
            .into_iter()
            .enumerate()
        {
            for layout in [StoreLayout::File, StoreLayout::Folder] {
                let target = folder
                    .path()
                    .join(format!("{field}-{number}-{layout:?}.cpx"));
                let options = ConvertOptions {
                    layout,
                    ..options(block, budget)
                };
                convert(&source, &target, &options).unwrap();
                check(&target, field);
            }
        }
    }
}

/// `target` holds the two modalities of [`write_input`].
fn check(target: &Path, field: &str) {
    let store = MultimodalStore::open(target).unwrap();
    let names: Vec<&str> = (store.modalities().iter())
        .map(|modality| modality.name.as_str())
        .collect();
    assert_eq!(names, ["protein", "rna"]);
    assert_eq!(store.schema().n_cells, N_CELLS as u64);
    assert_eq!(store.schema().n_features, 0);
    assert_eq!(store.schema().features.columns.len(), 1);
    for (name, kind) in [("protein", PROTEIN), ("rna", RNA)] {
        let modality = store.modality(name).unwrap();
        assert!(modality.same_cells);
        assert_eq!(store.cell_rows(name).unwrap().len(), N_CELLS);
        let expected: Vec<usize> = (0..TYPES.len())
            .filter(|&feature| TYPES[feature] == kind)
            .collect();
        let ids: Vec<String> = expected.iter().map(|id| format!("id{id}")).collect();
        let n_features = ids.len() as u64;
        assert_eq!(
            read_ids(&modality.path, TableAxis::Features, n_features).unwrap(),
            ids
        );
        let tiling = modality.schema.tiling;
        let mut indptr = vec![0_u64];
        let (mut indices, mut data) = (Vec::new(), Vec::new());
        for cell in 0..N_CELLS {
            for (position, &feature) in expected.iter().enumerate() {
                let value = count(cell, feature);
                if value != 0 {
                    indices.push(position as u32);
                    data.push(value);
                }
            }
            indptr.push(indices.len() as u64);
        }
        if field == "integer" {
            let layer =
                read_layer::<u32>(&modality.path, "counts", N_CELLS as u64, n_features, tiling)
                    .unwrap();
            assert_eq!((layer.indptr, layer.indices), (indptr, indices));
            assert_eq!(layer.data, data);
        } else {
            let layer =
                read_layer::<f32>(&modality.path, "counts", N_CELLS as u64, n_features, tiling)
                    .unwrap();
            let data: Vec<f32> = data.iter().map(|&value| value as f32).collect();
            assert_eq!((layer.indptr, layer.indices), (indptr, indices));
            assert_eq!(layer.data, data);
        }
        assert_eq!(source_of(&modality.path)["member"], kind);
    }
    let whole = source_of(target);
    assert_eq!(whole["kind"], "mtx");
    assert_eq!(whole.get("member"), None);
}

fn source_of(store: &Path) -> Value {
    let bytes = read_store_file(store, "provenance.json").unwrap();
    serde_json::from_slice::<Value>(&bytes).unwrap()["source"].clone()
}

#[test]
fn without_modalities_there_is_one_matrix() {
    let folder = tempfile::tempdir().unwrap();
    let source = write_input(folder.path(), "integer");
    let target = folder.path().join("plain.cpx");
    convert(&source, &target, &ConvertOptions::default()).unwrap();
    let schema = read_atlas_schema(&target).unwrap();
    assert_eq!(schema.n_features, TYPES.len() as u64);
    assert!(schema.modalities.is_empty());
}

#[test]
fn what_does_not_fit_the_input_is_refused() {
    let folder = tempfile::tempdir().unwrap();
    let source = write_input(folder.path(), "integer");
    let cases: [(Asked, &str, &str); 7] = [
        (&[], "CP-E104", "{}"),
        (
            &[("rna", RNA)],
            "CP-E120",
            "'Antibody Capture' (3 features)",
        ),
        (
            &[("rna", RNA), ("protein", "antibody capture")],
            "CP-E104",
            "'Gene Expression', 'Antibody Capture'",
        ),
        (
            &[("rna", RNA), ("again", RNA)],
            "CP-E104",
            "modalities['rna']",
        ),
        (&[("rna", RNA), ("RNA", PROTEIN)], "CP-E103", "RNA"),
        (&[("a/b", RNA), ("protein", PROTEIN)], "CP-E102", "a/b"),
        (&[("", RNA), ("protein", PROTEIN)], "CP-E102", "empty"),
    ];
    for (modalities, code, part) in cases {
        let options = ConvertOptions {
            modalities: pairs(modalities),
            ..ConvertOptions::default()
        };
        let error = refused(&source, &options);
        assert_eq!(error.code(), code, "{error}");
        let text = format!("{error} {}", error.hint());
        assert!(text.contains(part), "{text}");
    }
}

#[test]
fn a_matrix_that_fails_half_way_leaves_nothing() {
    let folder = tempfile::tempdir().unwrap();
    let source = write_input(folder.path(), "integer");
    let matrix = source.join("matrix.mtx");
    let text = std::fs::read_to_string(&matrix).unwrap();
    // The last cell's last entry, read after most cell blocks are written.
    let start = text.trim_end().rfind('\n').unwrap() + 1;
    let entry: Vec<&str> = text[start..].split_whitespace().collect();
    let broken = format!("{}{} {} -3\n", &text[..start], entry[0], entry[1]);
    std::fs::write(&matrix, broken).unwrap();
    assert_eq!(refused(&source, &options(1, 1)).code(), "CP-E121");
}
