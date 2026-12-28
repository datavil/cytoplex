//! Combining stores with modalities (issue 63): the bytes do not depend on the thread count, a
//! cell of a modality that its store's joint level lacks is an error, and joint columns keep
//! their ordered categories. The results are tested in `tests/test_concat_modalities.py`.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use cytoplex_core::ColumnDtype;
use cytoplex_store::{
    CellBlock, ConcatOptions, ConvertOptions, Join, LayerSpec, LayerWriteOptions, StoreLayout,
    StoreWriter, TableAxis, Tiling, ValueDtype, concat, open_atlas_schema,
};
use polars::prelude::{DataFrame, DataType, FrozenCategories, IntoColumn, NamedFrom, Series};

const TILING: Tiling = Tiling {
    cell_block_size: 16,
    feature_block_size: 8,
};
const LAYER_OPTIONS: LayerWriteOptions = LayerWriteOptions {
    nnz_chunk_size: 32,
    nnz_shard_size: 128,
    zstd_level: 3,
};

fn table(id_column: &str, ids: Vec<String>) -> DataFrame {
    let ids = Series::new(id_column.into(), ids).into_column();
    DataFrame::new(ids.len(), vec![ids]).unwrap()
}

/// A store of `n_cells` cells with 20 genes from `first_gene` and 5 proteins; the proteins lack
/// the first cell. Its joint level has the ordered column `stage`.
fn write_sample(path: &Path, prefix: &str, n_cells: usize, first_gene: usize) {
    let cells: Vec<String> = (0..n_cells).map(|cell| format!("{prefix}{cell}")).collect();
    let mut root =
        StoreWriter::create(path, &table("feature_id", Vec::new()), &[], TILING, false).unwrap();
    for (name, skip, genes) in [
        ("rna", 0, first_gene..first_gene + 20),
        ("protein", 1, 0..5),
    ] {
        let n_features = genes.len();
        let features = table(
            "feature_id",
            genes.map(|gene| format!("{name}{gene:02}")).collect(),
        );
        let spec = LayerSpec {
            name: "counts".to_owned(),
            dtype: ValueDtype::U32,
            options: LAYER_OPTIONS,
        };
        let mut writer = root.modality(name, &features, &[spec], 8).unwrap();
        let (mut indptr, mut indices, mut data) = (vec![0], Vec::new(), Vec::new());
        for cell in skip..n_cells {
            for feature in (0..n_features).filter(|feature| (cell * 7 + feature * 3) % 4 != 0) {
                indices.push(feature as u32);
                data.push((cell + feature) as u32 % 9 + 1);
            }
            indptr.push(indices.len() as u64);
        }
        let block = CellBlock::from_u32(indptr, indices, data, n_features as u64).unwrap();
        writer.push(&[block]).unwrap();
        writer
            .finish(&table("cell_id", cells[skip..].to_vec()), None)
            .unwrap();
    }
    let mut joint = table("cell_id", cells);
    let stages = FrozenCategories::new(["young", "old"]).unwrap();
    let stage: Vec<&str> = (0..n_cells)
        .map(|cell| ["young", "old"][cell % 2])
        .collect();
    let stage = Series::new("stage".into(), stage)
        .strict_cast(&DataType::from_frozen_categories(stages))
        .unwrap();
    joint.with_column(stage.into_column()).unwrap();
    root.mark_ordered(TableAxis::Cells, "stage");
    root.finish(&joint, None).unwrap();
}

fn samples(folder: &Path) -> [PathBuf; 2] {
    let paths = [folder.join("a.cpx"), folder.join("b.cpx")];
    write_sample(&paths[0], "a", 70, 0);
    write_sample(&paths[1], "b", 45, 7);
    paths
}

fn options(layout: StoreLayout) -> ConcatOptions {
    ConcatOptions {
        join: Join::Outer,
        convert: ConvertOptions {
            tiling: TILING,
            layer_options: LAYER_OPTIONS,
            layout,
            ..ConvertOptions::default()
        },
        ..ConcatOptions::default()
    }
}

/// Every file below `folder` but the records of the run.
fn files(folder: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut found = BTreeMap::new();
    let mut folders = vec![folder.to_path_buf()];
    while let Some(next) = folders.pop() {
        for entry in std::fs::read_dir(&next).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if path.file_name().unwrap() != "provenance.json" {
                let name = path.strip_prefix(folder).unwrap().to_path_buf();
                found.insert(name, std::fs::read(&path).unwrap());
            }
        }
    }
    found
}

#[test]
fn the_bytes_do_not_depend_on_the_threads() {
    let folder = tempfile::tempdir().unwrap();
    let sources = samples(folder.path());
    let written = |threads: usize| {
        let target = folder.path().join(format!("all{threads}.cpx"));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| concat(&sources, &target, &options(StoreLayout::Folder)))
            .unwrap();
        files(&target)
    };
    let one = written(1);
    assert!(
        one.keys()
            .any(|name| name.starts_with("modalities/protein/layers/counts"))
    );
    assert_eq!(one, written(2));
    assert_eq!(one, written(7));
}

#[test]
fn the_joint_level_has_every_cell_and_its_ordered_columns() {
    let folder = tempfile::tempdir().unwrap();
    let sources = samples(folder.path());
    for (name, layout) in [("folder", StoreLayout::Folder), ("file", StoreLayout::File)] {
        let target = folder.path().join(format!("{name}.cpx"));
        concat(&sources, &target, &options(layout)).unwrap();
        let schema = open_atlas_schema(&target).unwrap();
        assert_eq!((schema.n_cells, schema.n_features), (115, 0));
        let same: Vec<_> = (schema.modalities.iter())
            .map(|entry| (entry.name.as_str(), entry.same_cells))
            .collect();
        assert_eq!(same, [("rna", true), ("protein", false)]);
        let stage = (schema.cells.columns.iter())
            .find(|column| column.name == "stage")
            .unwrap();
        assert!(matches!(
            stage.dtype,
            ColumnDtype::Enum { ordered: true, .. }
        ));
    }
}

#[test]
fn a_cell_the_joint_level_lacks_is_an_error() {
    let folder = tempfile::tempdir().unwrap();
    let [a, b] = samples(folder.path());
    // The joint level of a store with other cells, as many.
    let other = folder.path().join("other.cpx");
    write_sample(&other, "x", 45, 7);
    std::fs::copy(other.join("cells.parquet"), b.join("cells.parquet")).unwrap();
    let target = folder.path().join("all.cpx");
    let error = concat(&[a, b.clone()], &target, &options(StoreLayout::Folder)).unwrap_err();
    assert_eq!(error.code(), "CP-E122", "{error}");
    let text = error.to_string();
    assert!(text.contains("modality 'rna' has cell 'b0'"), "{text}");
    assert!(text.contains(&b.display().to_string()), "{text}");
    assert!(!target.exists());
}
