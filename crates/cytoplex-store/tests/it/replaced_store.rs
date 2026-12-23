//! A scanned store that another one replaces (issue #77): every read through its
//! `AtlasSource` is `CP-E127` from then on, in both forms of a store and also in the middle of
//! a layer, whatever the new store holds.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::num::NonZeroUsize;
use std::path::Path;
use std::time::Duration;

use cytoplex_error::CytoplexError;
use cytoplex_store::{
    AtlasSource, AxisSelection, CellBlock, Embedding, FloatValues, LayerSpec, LayerWriteOptions,
    StoreLayout, StoreWriter, TableAxis, TileGrid, Tiling, ValueDtype,
};

use crate::store_writer::table;

const N_CELLS: u64 = 6;
const TILING: Tiling = Tiling {
    cell_block_size: 2,
    feature_block_size: 3,
};

/// A store of three cell blocks whose every value is `value`: all have the same schema.
fn write(layout: StoreLayout, target: &Path, value: u32) {
    // Two stores must not be written in one tick of a coarse file system clock.
    std::thread::sleep(Duration::from_millis(20));
    let spec = LayerSpec {
        name: "counts".to_owned(),
        dtype: ValueDtype::U32,
        options: LayerWriteOptions::default(),
    };
    let features = table("feature_id", "g", 1);
    let mut writer =
        StoreWriter::create_as(layout, target, &features, &[spec], TILING, true).unwrap();
    let rows = CellBlock::from_u32((0..=N_CELLS).collect(), vec![0; 6], vec![value; 6], 1).unwrap();
    writer.push(&[rows]).unwrap();
    writer.add_embedding(Embedding {
        name: "X".to_owned(),
        axis: cytoplex_core::Axis::Cells,
        width: 1,
        values: FloatValues::F32(vec![value as f32; 6]),
        pca: None,
    });
    writer
        .finish(&table("cell_id", "c", N_CELLS), None)
        .unwrap();
}

fn refused<T>(what: &str, read: Result<T, CytoplexError>) {
    match read {
        Ok(_) => panic!("{what} read another store"),
        Err(error) => assert_eq!(error.code(), "CP-E127", "{what}: {error}"),
    }
}

#[test]
fn every_read_of_a_replaced_store_is_refused() {
    for layout in [StoreLayout::Folder, StoreLayout::File] {
        let folder = tempfile::tempdir().unwrap();
        let store = folder.path().join("store.cpx");
        write(layout, &store, 1);
        let source = AtlasSource::scan_store(&store).unwrap();
        let schema = source.schema().unwrap();
        let grid = TileGrid::new(schema.n_cells, schema.n_features, schema.tiling).unwrap();
        let reader = source.layer_reader("counts", grid).unwrap();
        let all = AxisSelection::All;
        let mut blocks = reader.cell_blocks(&all, &all, NonZeroUsize::MIN).unwrap();
        assert!(blocks.next().unwrap().is_ok());

        write(layout, &store, 2);
        assert_eq!(AtlasSource::new(&store, None).schema().unwrap(), schema);
        refused("the next block", blocks.next().unwrap());
        assert!(blocks.next().is_none(), "the stream ends after an error");
        refused("schema", source.schema());
        refused("table", source.table(TableAxis::Cells));
        refused("layout", source.table_layout(TableAxis::Cells));
        refused("ids", source.ids(TableAxis::Cells, N_CELLS));
        refused("symbols", source.symbols(1));
        refused(
            "column",
            source.table_column(TableAxis::Cells, "cell_id", N_CELLS),
        );
        refused(
            "columns",
            source.table_columns(TableAxis::Cells, &["cell_id"], N_CELLS),
        );
        refused("reader", source.layer_reader("counts", grid));
        refused("densest", source.densest_block_percent("counts", grid));
        refused("layer", source.layer::<u32>("counts", N_CELLS, 1, TILING));
        refused("embedding", source.embedding("X"));
        // Another store explains why a member is missing.
        refused("graph", source.graph("none"));
        refused("provenance", source.provenance());

        // One that takes whichever store is there reads the new one.
        let any = AtlasSource::new(&store, None);
        let values = any.layer::<u32>("counts", N_CELLS, 1, TILING).unwrap().data;
        assert_eq!(values, [2; 6]);
    }
}

#[test]
fn a_store_that_is_gone_keeps_its_own_error() {
    for layout in [StoreLayout::Folder, StoreLayout::File] {
        let folder = tempfile::tempdir().unwrap();
        let store = folder.path().join("store.cpx");
        write(layout, &store, 1);
        let source = AtlasSource::scan_store(&store).unwrap();
        std::fs::rename(&store, folder.path().join("moved.cpx")).unwrap();
        let gone = source.schema().unwrap_err();
        assert_eq!(
            gone.code(),
            AtlasSource::new(&store, None).schema().unwrap_err().code()
        );
        assert_eq!(
            AtlasSource::scan_store(&store).unwrap_err().code(),
            gone.code()
        );
        // Moved back, it is the store that was scanned.
        std::fs::rename(folder.path().join("moved.cpx"), &store).unwrap();
        source.schema().unwrap();
    }
}
