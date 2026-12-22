//! `.h5ad` written straight from a stream (task 12.8): `H5adWriter` gives what a
//! `StoreWriter` store exported by 2.7's `sink_h5ad` gives (every member, attribute and
//! value), with explicit zeros in the blocks (dropped, as a store drops them), rows
//! split into uneven blocks and chunks smaller than an array; the bytes do not depend
//! on how the rows were split (R11); bad inputs get coded errors and leave nothing. The
//! parity with anndata itself is `tests/test_reproducibility.py`.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::path::Path;

use cytoplex_core::Axis;
use cytoplex_store::{
    CellBlock, Embedding, FloatValues, Graph, H5adWriter, LayerSpec, LayerWriteOptions,
    StoreWriter, TableAxis, ValueDtype, sink_h5ad,
};
use hdf5_metno::types::VarLenUnicode;
use hdf5_metno::{Dataset, File, Group};

use crate::export_h5ad::{
    N_CELLS, N_FEATURES, TILING, cell_table, feature_table, options, row_entries,
};

fn specs() -> Vec<LayerSpec> {
    ["counts", "scaled"]
        .into_iter()
        .zip([ValueDtype::U32, ValueDtype::F32])
        .map(|(name, dtype)| LayerSpec {
            name: name.to_owned(),
            dtype,
            options: LayerWriteOptions::default(),
        })
        .collect()
}

/// Rows `start..start + batch` as one block per layer, with an explicit zero in every
/// third row (feature 6 when the row has no entry there) and in `scaled` where the count
/// is 24 (`24 / 8 - 3 == 0`).
fn blocks(start: u64, batch: u64) -> Vec<CellBlock> {
    let mut indptr = vec![0_u64];
    let (mut indices, mut counts, mut scaled) = (Vec::new(), Vec::new(), Vec::new());
    for row in start..start + batch {
        let mut entries = row_entries(row);
        if row % 3 == 0 && entries.last().is_none_or(|&(feature, _)| feature < 6) {
            entries.push((6, 0));
        }
        for (feature, value) in entries {
            indices.push(feature);
            counts.push(value);
            scaled.push(value as f32 / 8.0 - 3.0);
        }
        indptr.push(indices.len() as u64);
    }
    vec![
        CellBlock::from_u32(indptr.clone(), indices.clone(), counts, N_FEATURES).unwrap(),
        CellBlock::from_f32(indptr, indices, scaled, N_FEATURES).unwrap(),
    ]
}

fn embeddings() -> Vec<Embedding> {
    vec![
        Embedding {
            name: "X_pca".to_owned(),
            axis: Axis::Cells,
            width: 2,
            values: FloatValues::F32((0..N_CELLS * 2).map(|value| value as f32 / 3.0).collect()),
            pca: None,
        },
        Embedding {
            name: "loadings".to_owned(),
            axis: Axis::Features,
            width: 3,
            values: FloatValues::F64(
                (0..N_FEATURES * 3)
                    .map(|value| value as f64 - 0.5)
                    .collect(),
            ),
            pca: None,
        },
    ]
}

/// Each cell linked to the next one.
fn graph() -> Graph {
    Graph {
        name: "connectivities".to_owned(),
        indptr: (0..=N_CELLS).map(|row| row.min(N_CELLS - 1)).collect(),
        indices: (1..N_CELLS as u32).collect(),
        weights: FloatValues::F32((1..N_CELLS).map(|cell| cell as f32 / 10.0).collect()),
    }
}

const BATCHES: [u64; 5] = [5, 1, 9, 0, 8];

/// The pre-12.8 path: a store, exported.
fn exported(directory: &Path) -> std::path::PathBuf {
    let store = directory.join("store.cpx");
    let mut writer =
        StoreWriter::create(&store, &feature_table(), &specs(), TILING, false).unwrap();
    writer.mark_ordered(TableAxis::Cells, "stage");
    let mut start = 0;
    for batch in BATCHES {
        writer.push(&blocks(start, batch)).unwrap();
        start += batch;
    }
    for embedding in embeddings() {
        writer.add_embedding(embedding);
    }
    writer.add_graph(graph());
    writer.finish(&cell_table(None), None).unwrap();
    let target = directory.join("exported.h5ad");
    sink_h5ad(&store, &target, &options(Some("counts"))).unwrap();
    target
}

/// The same rows through `H5adWriter`, split into `batches`, chunks of `chunk` values.
fn streamed(target: &Path, batches: &[u64], chunk: u64) {
    let mut writer = H5adWriter::create_chunked(
        target,
        &feature_table(),
        &specs(),
        Some("counts"),
        N_CELLS,
        false,
        chunk,
    )
    .unwrap();
    writer.mark_ordered(TableAxis::Cells, "stage");
    let mut start = 0;
    for &batch in batches {
        writer.push(&blocks(start, batch)).unwrap();
        start += batch;
    }
    assert_eq!(start, N_CELLS);
    for embedding in embeddings() {
        writer.add_embedding(embedding);
    }
    writer.add_graph(graph());
    writer
        .finish_checked(&cell_table(None), &|| Ok(()))
        .unwrap();
}

/// Every member below `group`, by full path.
fn members(group: &Group, prefix: &str, out: &mut Vec<String>) {
    for name in group.member_names().unwrap() {
        let path = format!("{prefix}/{name}");
        if let Ok(child) = group.group(&name) {
            members(&child, &path, out);
        }
        out.push(path);
    }
}

/// A dataset's raw bytes and HDF5 type, whatever its element type.
fn dataset_bytes(dataset: &Dataset) -> (String, Vec<usize>, Vec<u8>) {
    let descriptor = dataset.dtype().unwrap().to_descriptor().unwrap();
    let bytes = match &descriptor {
        hdf5_metno::types::TypeDescriptor::VarLenUnicode => dataset
            .read_raw::<VarLenUnicode>()
            .unwrap()
            .iter()
            .flat_map(|text| {
                let mut bytes = text.as_str().as_bytes().to_vec();
                bytes.push(0);
                bytes
            })
            .collect(),
        // Every other element as unsigned integers of its size, little-endian.
        _ => match dataset.dtype().unwrap().size() {
            1 => dataset.read_raw::<u8>().unwrap(),
            2 => le_bytes(dataset.read_raw::<u16>().unwrap(), u16::to_le_bytes),
            4 => le_bytes(dataset.read_raw::<u32>().unwrap(), u32::to_le_bytes),
            8 => le_bytes(dataset.read_raw::<u64>().unwrap(), u64::to_le_bytes),
            size => panic!("no {size}-byte elements in an .h5ad"),
        },
    };
    (format!("{descriptor:?}"), dataset.shape(), bytes)
}

fn le_bytes<T: Copy, const N: usize>(values: Vec<T>, bytes: fn(T) -> [u8; N]) -> Vec<u8> {
    values.into_iter().flat_map(bytes).collect()
}

/// Every attribute of `location`: name, type and values as text.
fn attributes(location: &hdf5_metno::Location) -> Vec<(String, String)> {
    location
        .attr_names()
        .unwrap()
        .into_iter()
        .map(|name| {
            let attribute = location.attr(&name).unwrap();
            let descriptor = attribute.dtype().unwrap().to_descriptor().unwrap();
            let value = match &descriptor {
                hdf5_metno::types::TypeDescriptor::VarLenUnicode => {
                    format!("{:?}", attribute.read_raw::<VarLenUnicode>().unwrap())
                }
                hdf5_metno::types::TypeDescriptor::Integer(_) => {
                    format!("{:?}", attribute.read_raw::<i64>().unwrap())
                }
                hdf5_metno::types::TypeDescriptor::Boolean => {
                    format!("{:?}", attribute.read_raw::<bool>().unwrap())
                }
                _ => format!("{:?}", attribute.read_raw::<f64>().unwrap()),
            };
            (
                name,
                format!("{descriptor:?} {:?} {value}", attribute.shape()),
            )
        })
        .collect()
}

fn assert_same_content(expected: &Path, actual: &Path) {
    let (expected, actual) = (File::open(expected).unwrap(), File::open(actual).unwrap());
    let (mut expected_members, mut actual_members) = (Vec::new(), Vec::new());
    members(&expected, "", &mut expected_members);
    members(&actual, "", &mut actual_members);
    expected_members.sort();
    actual_members.sort();
    assert_eq!(expected_members, actual_members);
    assert_eq!(attributes(&expected), attributes(&actual), "/");
    for member in &expected_members {
        if let Ok(group) = expected.group(member) {
            let other = actual.group(member).unwrap();
            assert_eq!(attributes(&group), attributes(&other), "{member}");
        } else {
            let (dataset, other) = (
                expected.dataset(member).unwrap(),
                actual.dataset(member).unwrap(),
            );
            assert_eq!(attributes(&dataset), attributes(&other), "{member}");
            assert_eq!(dataset_bytes(&dataset), dataset_bytes(&other), "{member}");
        }
    }
}

#[test]
fn streamed_h5ad_has_the_exports_content() {
    let directory = tempfile::tempdir().unwrap();
    let expected = exported(directory.path());
    // A chunk of 4 values: every array crosses chunk boundaries inside a block.
    for (index, chunk) in [4, 5, 1 << 18].into_iter().enumerate() {
        let target = directory.path().join(format!("streamed-{index}.h5ad"));
        streamed(&target, &BATCHES, chunk);
        assert_same_content(&expected, &target);
    }
    // The explicit zeros were dropped: the counts layer holds no 0.
    let file = File::open(directory.path().join("streamed-0.h5ad")).unwrap();
    let counts = file.dataset("X/data").unwrap().read_raw::<u32>().unwrap();
    assert!(!counts.is_empty() && !counts.contains(&0));
}

#[test]
fn bytes_do_not_depend_on_how_rows_are_split() {
    let directory = tempfile::tempdir().unwrap();
    let mut files = Vec::new();
    for (index, batches) in [vec![N_CELLS], BATCHES.to_vec(), vec![1; N_CELLS as usize]]
        .iter()
        .enumerate()
    {
        let target = directory.path().join(format!("split-{index}.h5ad"));
        streamed(&target, batches, 4);
        files.push(std::fs::read(target).unwrap());
    }
    assert_eq!(files[0], files[1]);
    assert_eq!(files[0], files[2]);
}

#[test]
fn fits_bounds_int32_positions() {
    assert!(H5adWriter::fits(0, 0));
    assert!(H5adWriter::fits(1, i32::MAX as u64));
    assert!(!H5adWriter::fits(2, i32::MAX as u64));
    assert!(H5adWriter::fits(1_000_000, 2_000));
    assert!(!H5adWriter::fits(1_000_000, 20_000));
    assert!(!H5adWriter::fits(u64::MAX, 2));
}

#[test]
fn bad_inputs_are_coded_and_leave_nothing() {
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("out.h5ad");
    let create = |x_layer: Option<&str>, max_cells: u64| {
        H5adWriter::create(
            &target,
            &feature_table(),
            &specs(),
            x_layer,
            max_cells,
            false,
        )
    };
    let code =
        |result: Result<H5adWriter, cytoplex_error::CytoplexError>| result.err().unwrap().code();
    assert_eq!(code(create(Some("count"), N_CELLS)), "CP-E109");
    assert_eq!(code(create(Some("counts"), u64::MAX / 2)), "CP-E105");
    // More rows than announced.
    let mut writer = create(Some("counts"), 3).unwrap();
    assert_eq!(writer.push(&blocks(0, 4)).unwrap_err().code(), "CP-E105");
    // A block per layer, or CP-E117.
    assert_eq!(
        writer.push(&blocks(0, 1)[..1]).unwrap_err().code(),
        "CP-E117"
    );
    drop(writer);
    // A cell table of the wrong height; an ordered column that is not an Enum.
    let mut writer = create(Some("counts"), N_CELLS).unwrap();
    writer.push(&blocks(0, 2)).unwrap();
    assert_eq!(
        writer
            .finish_checked(&cell_table(None), &|| Ok(()))
            .unwrap_err()
            .code(),
        "CP-E119"
    );
    let mut writer = create(None, N_CELLS).unwrap();
    writer.push(&blocks(0, N_CELLS)).unwrap();
    writer.mark_ordered(TableAxis::Cells, "int16");
    assert_eq!(
        writer
            .finish_checked(&cell_table(None), &|| Ok(()))
            .unwrap_err()
            .code(),
        "CP-E112"
    );
    // A failing last check stops the rename.
    let mut writer = create(None, N_CELLS).unwrap();
    writer.push(&blocks(0, N_CELLS)).unwrap();
    let cancelled = writer.finish_checked(&cell_table(None), &|| {
        Err(cytoplex_error::CytoplexError::Cancelled { done: 0, total: 0 })
    });
    assert_eq!(cancelled.unwrap_err().code(), "CP-E503");
    // Nothing is left: no target, no temporary file.
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
    // An existing target is CP-E123 unless overwrite is set.
    std::fs::write(&target, b"old").unwrap();
    assert_eq!(code(create(None, N_CELLS)), "CP-E123");
}
