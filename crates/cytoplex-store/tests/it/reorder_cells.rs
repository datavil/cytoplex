//! `write_reordered` (issue #56): a store written as a modality with its cells in another order
//! holds the same rows, table, embeddings, graphs and marks at their new places, whatever the
//! batch, and equals byte for byte what writing the rows in that order gives.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use cytoplex_core::{Axis, Lineage};
use cytoplex_error::CytoplexError;
use cytoplex_store::{
    AtlasSource, CellBlock, Embedding, FloatValues, Graph, LayerSpec, LayerWriteOptions,
    StoreLayout, StoreWriter, TableAxis, Tiling, ValueDtype, modality_path, write_reordered,
};
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};

const TILING: Tiling = Tiling {
    cell_block_size: 4,
    feature_block_size: 3,
};
const N_CELLS: u64 = 23;
const N_FEATURES: u64 = 8;

fn go() -> Result<(), CytoplexError> {
    Ok(())
}

/// Entry (`cell`, `feature`), 0 for about a third of them and for every one of cell 5.
fn value(cell: u64, feature: u64) -> u32 {
    let hash = (cell * 31 + feature * 17 + 7) % 11;
    if cell == 5 || hash < 4 {
        0
    } else {
        hash as u32
    }
}

fn rows(cells: &[u64]) -> (Vec<u64>, Vec<u32>, Vec<u32>) {
    let (mut indptr, mut indices, mut data) = (vec![0], Vec::new(), Vec::new());
    for &cell in cells {
        for feature in 0..N_FEATURES {
            if value(cell, feature) > 0 {
                indices.push(feature as u32);
                data.push(value(cell, feature));
            }
        }
        indptr.push(indices.len() as u64);
    }
    (indptr, indices, data)
}

fn table(columns: Vec<Series>) -> DataFrame {
    let height = columns[0].len();
    DataFrame::new(
        height,
        columns.into_iter().map(IntoColumn::into_column).collect(),
    )
    .unwrap()
}

/// Write the cells numbered `cells`, in that order, with `writer`.
fn write(mut writer: StoreWriter, cells: &[u64]) {
    let (indptr, indices, data) = rows(cells);
    let floats = data.iter().map(|&value| value as f32 / 3.0).collect();
    let counts = CellBlock::from_u32(indptr.clone(), indices.clone(), data, N_FEATURES).unwrap();
    let scaled = CellBlock::from_f32(indptr, indices, floats, N_FEATURES).unwrap();
    writer.push(&[counts, scaled]).unwrap();
    writer.set_default_layer("scaled").unwrap();
    writer.set_lineage(
        TableAxis::Cells,
        "total",
        Lineage {
            layer: "counts".to_owned(),
            node: "1".to_owned(),
        },
    );
    writer.mark_from_cells("mean");
    writer.add_embedding(Embedding {
        name: "X_pca".to_owned(),
        axis: Axis::Cells,
        width: 2,
        values: FloatValues::F64(
            (cells.iter())
                .flat_map(|&cell| [cell as f64, -(cell as f64)])
                .collect(),
        ),
        pca: None,
    });
    writer.add_embedding(Embedding {
        name: "PCs".to_owned(),
        axis: Axis::Features,
        width: 1,
        values: FloatValues::F32((0..N_FEATURES).map(|feature| feature as f32).collect()),
        pca: None,
    });
    // An edge from each cell to the next two by number, none from the last.
    let (mut indptr, mut indices, mut weights) = (vec![0], Vec::new(), Vec::new());
    for &cell in cells {
        let mut row: Vec<(u32, f32)> = (cells.iter().zip(0_u32..))
            .filter(|(other, _)| **other == cell + 1 || **other == cell + 2)
            .map(|(&other, at)| (at, (cell * 100 + other) as f32))
            .collect();
        row.sort_by_key(|(at, _)| *at);
        indices.extend(row.iter().map(|(at, _)| *at));
        weights.extend(row.iter().map(|(_, weight)| *weight));
        indptr.push(indices.len() as u64);
    }
    writer.add_graph(Graph {
        name: "next".to_owned(),
        indptr,
        indices,
        weights: FloatValues::F32(weights),
    });
    let names: Vec<String> = cells.iter().map(|cell| format!("c{cell}")).collect();
    let total: Vec<u64> = cells.to_vec();
    let cells = table(vec![
        Series::new("cell_id".into(), names),
        Series::new("total".into(), total),
    ]);
    writer.finish(&cells, None).unwrap();
}

fn features() -> DataFrame {
    let ids: Vec<String> = (0..N_FEATURES)
        .map(|feature| format!("g{feature}"))
        .collect();
    let mean: Vec<f64> = (0..N_FEATURES).map(|feature| feature as f64).collect();
    table(vec![
        Series::new("feature_id".into(), ids),
        Series::new("mean".into(), mean),
    ])
}

fn layers() -> Vec<LayerSpec> {
    [("counts", ValueDtype::U32), ("scaled", ValueDtype::F32)]
        .map(|(name, dtype)| LayerSpec {
            name: name.to_owned(),
            dtype,
            options: LayerWriteOptions::default(),
        })
        .to_vec()
}

fn root(target: &Path) -> StoreWriter {
    let none = table(vec![Series::new("feature_id".into(), Vec::<String>::new())]);
    StoreWriter::create_as(StoreLayout::Folder, target, &none, &[], TILING, false).unwrap()
}

/// Every file of a modality but `provenance.json`, which has the time of the run.
fn files(modality: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut found = BTreeMap::new();
    let mut folders = vec![modality.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if !path.ends_with("provenance.json") {
                let name = path.strip_prefix(modality).unwrap().to_path_buf();
                found.insert(name, std::fs::read(path).unwrap());
            }
        }
    }
    found
}

#[test]
fn a_store_in_another_order_is_the_store_written_in_that_order() {
    let folder = tempfile::tempdir().unwrap();
    let source = folder.path().join("source.cpx");
    let in_order: Vec<u64> = (0..N_CELLS).collect();
    let writer = StoreWriter::create(&source, &features(), &layers(), TILING, false).unwrap();
    write(writer, &in_order);

    // Every cell once, far from its place, and none moved.
    let shuffled: Vec<u64> = (0..N_CELLS).map(|at| (at * 7 + 3) % N_CELLS).collect();
    for (name, cells) in [("shuffled", shuffled), ("same", in_order)] {
        let direct = folder.path().join(format!("{name}_direct.cpx"));
        let mut parent = root(&direct);
        write(
            parent
                .modality("m", &features(), &layers(), TILING.feature_block_size)
                .unwrap(),
            &cells,
        );
        let order: Vec<String> = cells.iter().map(|cell| format!("c{cell}")).collect();
        let ids = table(vec![Series::new("cell_id".into(), order.clone())]);
        parent.finish(&ids, None).unwrap();
        let expected = files(&modality_path(&direct, "m"));
        // One cell block at a time, a few, and all at once.
        for batch in [1, 100, 1 << 20] {
            let target = folder.path().join(format!("{name}_{batch}.cpx"));
            let mut parent = root(&target);
            let from = AtlasSource::scan_store(&source).unwrap();
            write_reordered(&from, &order, &mut parent, "m", batch, &go).unwrap();
            parent.finish(&ids, None).unwrap();
            let found = files(&modality_path(&target, "m"));
            assert_eq!(
                found.keys().collect::<Vec<_>>(),
                expected.keys().collect::<Vec<_>>()
            );
            for (file, bytes) in &expected {
                assert!(found[file] == *bytes, "{name} {batch} {}", file.display());
            }
            let record = modality_path(&target, "m").join("provenance.json");
            let record: serde_json::Value =
                serde_json::from_slice(&std::fs::read(record).unwrap()).unwrap();
            assert!(record["plan"].is_null());
        }
    }
}

#[test]
fn an_order_that_is_not_every_cell_once_is_refused() {
    let folder = tempfile::tempdir().unwrap();
    let source = folder.path().join("source.cpx");
    let writer = StoreWriter::create(&source, &features(), &layers(), TILING, false).unwrap();
    write(writer, &(0..N_CELLS).collect::<Vec<_>>());
    let from = AtlasSource::scan_store(&source).unwrap();
    let whole: Vec<String> = (0..N_CELLS).map(|cell| format!("c{cell}")).collect();
    let mut twice = whole.clone();
    twice[3] = "c4".to_owned();
    let mut unknown = whole.clone();
    unknown[3] = "d".to_owned();
    let more: Vec<String> = whole.iter().chain([&whole[0]]).cloned().collect();
    for order in [&whole[1..], &twice, &unknown, &more, &[]] {
        let mut parent = root(&folder.path().join("target.cpx"));
        let error = write_reordered(&from, order, &mut parent, "m", 100, &go).unwrap_err();
        assert_eq!(error.code(), "CP-E104", "{error}");
    }
    assert!(!folder.path().join("target.cpx").exists());
}
