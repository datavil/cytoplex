//! `H5muWriter` (issue #59): the maps that link the parts of an `.h5mu` file are right for
//! modalities with other cells, in another order, or none; a modality written from a store is
//! the one written from a stream; and what cannot be written is refused with a code and leaves
//! nothing at the target. What `mudata` reads from the file is in `tests/test_sink_h5mu.py`.
#![allow(clippy::unwrap_used)]

use std::path::Path;

use cytoplex_core::Axis;
use cytoplex_error::CytoplexError;
use cytoplex_store::{
    CellBlock, Embedding, FloatValues, H5muWriter, LayerSpec, LayerWriteOptions, StoreWriter,
    ValueDtype,
};
use hdf5_metno::File;
use hdf5_metno::types::VarLenUnicode;
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};

use crate::export_h5ad::{TILING, options};

fn ids(column: &str, ids: &[&str]) -> DataFrame {
    DataFrame::new(
        ids.len(),
        vec![Series::new(column.into(), ids).into_column()],
    )
    .unwrap()
}

fn layer() -> Vec<LayerSpec> {
    vec![LayerSpec {
        name: "counts".to_owned(),
        dtype: ValueDtype::U32,
        options: LayerWriteOptions::default(),
    }]
}

/// One entry per cell, in the first feature.
fn block(cells: &[&str], features: &[&str]) -> CellBlock {
    let n = cells.len() as u64;
    let values = (1..=n as u32).collect();
    CellBlock::from_u32(
        (0..=n).collect(),
        vec![0; cells.len()],
        values,
        features.len() as u64,
    )
    .unwrap()
}

fn go() -> Result<(), CytoplexError> {
    Ok(())
}

fn create(target: &Path, names: &[&str]) -> Result<H5muWriter, CytoplexError> {
    let names: Vec<String> = names.iter().map(|&name| name.to_owned()).collect();
    H5muWriter::create(target, &names, false)
}

fn add(file: &mut H5muWriter, name: &str, cells: &[&str], features: &[&str]) {
    let table = ids("feature_id", features);
    let mut part = file
        .modality(name, &table, &layer(), Some("counts"), cells.len() as u64)
        .unwrap();
    if !cells.is_empty() {
        part.push(&[block(cells, features)]).unwrap();
    }
    part.finish_checked(&ids("cell_id", cells), &go).unwrap();
}

fn embedding(name: &str, cells: u64) -> Embedding {
    Embedding {
        name: name.to_owned(),
        axis: Axis::Cells,
        width: 1,
        values: FloatValues::F32(vec![0.5; cells as usize]),
        pca: None,
    }
}

fn is_empty(folder: &Path) -> bool {
    std::fs::read_dir(folder).unwrap().next().is_none()
}

#[test]
fn the_maps_link_the_parts() {
    let folder = tempfile::tempdir().unwrap();
    let target = folder.path().join("out.h5mu");
    let mut file = create(&target, &["same", "other", "none"]).unwrap();
    add(&mut file, "same", &["a", "b", "c"], &["g1", "g2"]);
    add(&mut file, "other", &["c", "a"], &["g2", "p1", "p2"]);
    add(&mut file, "none", &[], &["q"]);
    file.add_embedding(embedding("X_joint", 3));
    let warning = file
        .finish_checked(&ids("cell_id", &["a", "b", "c"]), &go)
        .unwrap()
        .unwrap();
    assert!(warning.starts_with("1 feature name(s)"), "{warning}");
    assert!(warning.contains("'g2' (same, other)."), "{warning}");

    let bytes = std::fs::read(&target).unwrap();
    assert!(bytes.starts_with(b"MuData (format-version=0.1.0;creator=cytoplex;"));
    assert_eq!(bytes[511], 0);
    assert_eq!(&bytes[512..516], b"\x89HDF");

    let file = File::open(&target).unwrap();
    let map = |name: &str| file.dataset(name).unwrap().read_raw::<u32>().unwrap();
    let flags = |name: &str| file.dataset(name).unwrap().read_raw::<bool>().unwrap();
    assert_eq!(map("obsmap/same"), [1, 2, 3]);
    assert_eq!(map("obsmap/other"), [2, 0, 1]);
    assert_eq!(map("obsmap/none"), [0, 0, 0]);
    assert_eq!(flags("obsm/other"), [true, false, true]);
    assert_eq!(file.dataset("obsm/other").unwrap().shape(), [3, 1]);
    assert_eq!(map("varmap/same"), [1, 2, 0, 0, 0, 0]);
    assert_eq!(map("varmap/other"), [0, 0, 1, 2, 3, 0]);
    assert_eq!(map("varmap/none"), [0, 0, 0, 0, 0, 1]);
    assert_eq!(flags("varm/same"), [true, true, false, false, false, false]);
    let names = file.dataset("var/feature_id").unwrap();
    let names = names.read_raw::<VarLenUnicode>().unwrap();
    let names: Vec<&str> = names.iter().map(VarLenUnicode::as_str).collect();
    assert_eq!(names, ["g1", "g2", "g2", "p1", "p2", "q"]);
    assert!(file.dataset("obsm/X_joint").is_ok());
    let axis = file.attr("axis").unwrap().read_scalar::<i64>().unwrap();
    assert_eq!(axis, 0);
}

#[test]
fn a_modality_from_a_store_is_the_one_from_a_stream() {
    let folder = tempfile::tempdir().unwrap();
    let (cells, features) = (["a", "b"], ["g1", "g2"]);
    let store = folder.path().join("rna.cpx");
    let table = ids("feature_id", &features);
    let mut writer = StoreWriter::create(&store, &table, &layer(), TILING, false).unwrap();
    writer.push(&[block(&cells, &features)]).unwrap();
    writer.finish(&ids("cell_id", &cells), None).unwrap();

    let mut written = Vec::new();
    for from_store in [false, true] {
        let target = folder.path().join(format!("{from_store}.h5mu"));
        let mut file = create(&target, &["rna"]).unwrap();
        if from_store {
            file.export_modality("rna", &store, &options(Some("counts")))
                .unwrap();
        } else {
            add(&mut file, "rna", &cells, &features);
        }
        let warning = file.finish_checked(&ids("cell_id", &cells), &go).unwrap();
        assert_eq!(warning, None);
        let file = File::open(&target).unwrap();
        let part = file.group("mod/rna").unwrap();
        let mut members = part.member_names().unwrap();
        members.sort();
        written.push((
            members,
            part.dataset("X/data").unwrap().read_raw::<u32>().unwrap(),
            part.dataset("X/indptr").unwrap().read_raw::<i32>().unwrap(),
            file.dataset("obsmap/rna")
                .unwrap()
                .read_raw::<u32>()
                .unwrap(),
        ));
    }
    assert_eq!(written[0], written[1]);
}

#[test]
fn what_cannot_be_written_is_refused_and_leaves_nothing() {
    let folder = tempfile::tempdir().unwrap();
    let target = folder.path().join("out.h5mu");
    let start = || {
        let mut file = create(&target, &["rna", "protein"]).unwrap();
        add(&mut file, "rna", &["a", "b"], &["g1"]);
        file
    };
    let joint = ids("cell_id", &["a", "b"]);
    let features = ids("feature_id", &["g1"]);

    assert_eq!(create(&target, &["a/b"]).err().unwrap().code(), "CP-E102");
    assert_eq!(
        create(&target, &["a", "A"]).err().unwrap().code(),
        "CP-E103"
    );

    // One is missing, unknown or written before.
    let error = start().finish_checked(&joint, &go).unwrap_err();
    assert_eq!(error.code(), "CP-E110");
    assert!(error.to_string().contains("mod/protein"), "{error}");
    for (name, code) in [("rna", "CP-E103"), ("RNA", "CP-E109")] {
        let error = start().modality(name, &features, &layer(), None, 1).err();
        assert_eq!(error.unwrap().code(), code);
    }

    // A cell that the joint level lacks.
    let mut file = start();
    add(&mut file, "protein", &["b", "z"], &["p1"]);
    let error = file.finish_checked(&joint, &go).unwrap_err();
    assert_eq!(error.code(), "CP-E113");
    assert!(
        error.to_string().contains("'z' of modality 'protein'"),
        "{error}"
    );

    // An embedding in the place of the cells a modality has.
    let mut file = start();
    add(&mut file, "protein", &["b"], &["p1"]);
    file.add_embedding(embedding("protein", 2));
    let error = file.finish_checked(&joint, &go).unwrap_err();
    assert_eq!(error.code(), "CP-E124");

    // The check that runs last.
    let mut file = start();
    add(&mut file, "protein", &["b"], &["p1"]);
    let error = file
        .finish_checked(&joint, &|| {
            Err(CytoplexError::Cancelled { done: 0, total: 0 })
        })
        .unwrap_err();
    assert_eq!(error.code(), "CP-E503");

    drop(start());
    assert!(is_empty(folder.path()));
}
