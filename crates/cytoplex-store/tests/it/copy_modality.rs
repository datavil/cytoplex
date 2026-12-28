//! `StoreWriter::copy_modality` (issue #56): a modality of another store is copied with the same
//! bytes, from and to both layouts, small and large files alike, and what cannot be a modality
//! of the new store is refused with nothing left at the target.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use cytoplex_error::CytoplexError;
use cytoplex_store::{
    CellBlock, LayerSpec, LayerWriteOptions, StoreLayout, StoreWriter, Tiling, ValueDtype,
    modality_path, unpack,
};
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};

const CELLS: u64 = 3000;
const LAYOUTS: [StoreLayout; 2] = [StoreLayout::Folder, StoreLayout::File];

fn tiling(cell_block_size: u64) -> Tiling {
    Tiling {
        cell_block_size,
        feature_block_size: 512,
    }
}

fn ids(column: &str, prefix: &str, n: u64) -> DataFrame {
    let ids: Vec<String> = (0..n).map(|row| format!("{prefix}{row}")).collect();
    DataFrame::new(
        ids.len(),
        vec![Series::new(column.into(), ids).into_column()],
    )
    .unwrap()
}

fn go() -> Result<(), CytoplexError> {
    Ok(())
}

fn root(target: &Path, layout: StoreLayout, cell_block_size: u64) -> StoreWriter {
    let none = ids("feature_id", "g", 0);
    StoreWriter::create_as(layout, target, &none, &[], tiling(cell_block_size), false).unwrap()
}

/// A store with the modality `rna`, whose layer has a file above the 4 MiB copied at once.
fn write_cite(target: &Path, layout: StoreLayout) {
    let n_features = 600_u64;
    let mut root = root(target, layout, 512);
    let layer = LayerSpec {
        name: "x".to_owned(),
        dtype: ValueDtype::F32,
        options: LayerWriteOptions {
            nnz_chunk_size: 1 << 16,
            nnz_shard_size: 1 << 22,
            zstd_level: 1,
        },
    };
    let features = ids("feature_id", "g", n_features);
    let mut rna = root.modality("rna", &features, &[layer], 512).unwrap();
    // Values that do not compress: a multiplicative hash of the entry's number.
    let entries = CELLS * n_features;
    let data = (0..entries)
        .map(|at| f32::from_bits((at as u32).wrapping_mul(2_654_435_761) >> 8 | 0x3f00_0000))
        .collect();
    let block = CellBlock::from_f32(
        (0..=CELLS).map(|row| row * n_features).collect(),
        (0..CELLS).flat_map(|_| 0..n_features as u32).collect(),
        data,
        n_features,
    )
    .unwrap();
    rna.push(&[block]).unwrap();
    let cells = ids("cell_id", "c", CELLS);
    rna.finish(&cells, None).unwrap();
    root.finish(&cells, None).unwrap();
}

/// The files of the modality `rna` of a store in either layout.
fn files(store: &Path, scratch: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut folder = store.to_path_buf();
    if store.is_file() {
        folder = scratch.join("unpacked");
        unpack(store, &folder, true).unwrap();
    }
    let start = modality_path(&folder, "rna");
    let mut found = BTreeMap::new();
    let mut folders = vec![start.clone()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else {
                let name = path.strip_prefix(&start).unwrap().to_path_buf();
                found.insert(name, std::fs::read(path).unwrap());
            }
        }
    }
    found
}

#[test]
fn a_copy_has_the_same_bytes_in_every_layout() {
    let folder = tempfile::tempdir().unwrap();
    for (number, from) in LAYOUTS.into_iter().enumerate() {
        let source = folder.path().join(format!("source{number}.cpx"));
        write_cite(&source, from);
        let expected = files(&source, folder.path());
        assert!(expected.values().any(|file| file.len() > 4 << 20));
        for to in LAYOUTS {
            let target = folder.path().join(format!("{number}{to:?}.cpx"));
            let mut root = root(&target, to, 512);
            root.copy_modality("rna", &modality_path(&source, "rna"), &go)
                .unwrap();
            // The root's cells may have another order; those of the modality stay.
            let cells = ids("cell_id", "c", CELLS).reverse();
            root.finish(&cells, None).unwrap();
            assert!(files(&target, folder.path()) == expected, "{from:?} {to:?}");
            let schema = cytoplex_store::open_atlas_schema(&target).unwrap();
            assert!(!schema.modalities[0].same_cells);
        }
    }
}

#[test]
fn what_cannot_be_copied_is_refused_and_leaves_nothing() {
    let folder = tempfile::tempdir().unwrap();
    let source = folder.path().join("source.cpx");
    write_cite(&source, StoreLayout::File);
    let rna = modality_path(&source, "rna");
    let target = folder.path().join("target.cpx");
    let cases: [(&str, &Path, u64, &str); 5] = [
        ("a/b", &rna, 512, "CP-E102"),
        ("rna", &rna, 256, "CP-E104"),
        ("rna", &modality_path(&source, "atac"), 512, "CP-E116"),
        ("rna", &folder.path().join("none.cpx"), 512, "CP-E116"),
        // The joint level is no modality.
        ("rna", &source, 512, "CP-E131"),
    ];
    for layout in LAYOUTS {
        for (name, from, block, code) in cases {
            let mut root = root(&target, layout, block);
            let error = root.copy_modality(name, from, &go).unwrap_err();
            assert_eq!(error.code(), code, "{name} {}: {error}", from.display());
        }
        let mut root = root(&target, layout, 512);
        let stop = || Err(CytoplexError::Cancelled { done: 0, total: 1 });
        let error = root.copy_modality("rna", &rna, &stop).unwrap_err();
        assert_eq!(error.code(), "CP-E503");
        // Copied in part, it is not a modality to finish with.
        assert!(root.finish(&ids("cell_id", "c", CELLS), None).is_err());
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 1);
    }
}
