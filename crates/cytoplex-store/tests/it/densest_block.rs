//! How full a layer's fullest cell block is, against the mean (issue #2): a memory limit
//! has to hold for that block. The same for a store and an `.h5ad` file, with a short last
//! block and an empty layer, without reading an entry.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::path::Path;

use crate::export_h5ad::options;
use cytoplex_store::{
    AtlasSource, CellBlock, LayerSpec, LayerWriteOptions, StoreWriter, TileGrid, Tiling,
    ValueDtype, open_atlas_schema, sink_h5ad,
};
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};

const N_FEATURES: u64 = 8;
const TILING: Tiling = Tiling {
    cell_block_size: 4,
    feature_block_size: 3,
};

fn ids(name: &str, prefix: &str, n: usize) -> DataFrame {
    let ids: Vec<String> = (0..n).map(|row| format!("{prefix}{row}")).collect();
    DataFrame::new(n, vec![Series::new(name.into(), ids).into_column()]).unwrap()
}

/// A store at `target` whose cell `i` holds its first `per_cell[i]` features.
fn write(target: &Path, per_cell: &[u32]) {
    let specs = [LayerSpec {
        name: "counts".to_owned(),
        dtype: ValueDtype::U32,
        options: LayerWriteOptions::default(),
    }];
    let features = ids("feature_id", "G", N_FEATURES as usize);
    let mut writer = StoreWriter::create(target, &features, &specs, TILING, false).unwrap();
    let mut indptr = vec![0_u64];
    let mut indices = Vec::new();
    for &features in per_cell {
        indices.extend(0..features);
        indptr.push(indices.len() as u64);
    }
    let data = vec![1_u32; indices.len()];
    let block = CellBlock::from_u32(indptr, indices, data, N_FEATURES).unwrap();
    writer.push(&[block]).unwrap();
    writer
        .finish(&ids("cell_id", "c", per_cell.len()), None)
        .unwrap();
}

/// The percentage of a store, and of the `.h5ad` file exported from it.
fn densest(per_cell: &[u32]) -> (u64, u64) {
    let directory = tempfile::tempdir().unwrap();
    let store = directory.path().join("store.cpx");
    write(&store, per_cell);
    let file = directory.path().join("file.h5ad");
    sink_h5ad(&store, &file, &options(Some("counts"))).unwrap();
    let schema = open_atlas_schema(&store).unwrap();
    let grid = TileGrid::new(schema.n_cells, schema.n_features, schema.tiling).unwrap();
    // No entry is read: a store without them says the same.
    for array in ["indices", "data", "indptr"] {
        let chunks = store.join("layers/counts").join(array).join("c");
        if chunks.exists() {
            std::fs::remove_dir_all(chunks).unwrap();
        }
    }
    let of = |path: &Path, layer: &str| {
        AtlasSource::new(path, None)
            .densest_block_percent(layer, grid)
            .unwrap()
    };
    // `X` is scanned as `counts`.
    (of(&store, "counts"), of(&file, "counts"))
}

#[test]
fn the_fullest_block_is_found() {
    // Even cells: the mean.
    assert_eq!(densest(&[2; 12]), (100, 100));
    // 24 entries, 8 cells: the second block holds 20 where the mean is 12.
    assert_eq!(densest(&[1, 1, 1, 1, 5, 5, 5, 5]), (167, 167));
    // A short last block counts against its own 2 rows: 16 entries of 20 in 6 cells, where
    // 2 rows of mean density hold 6 2/3.
    assert_eq!(densest(&[1, 1, 1, 1, 8, 8]), (240, 240));
    // An empty layer has no fuller block than the mean.
    assert_eq!(densest(&[0; 6]), (100, 100));
}
