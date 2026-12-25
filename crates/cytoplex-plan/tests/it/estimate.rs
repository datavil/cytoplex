//! Task 4.6: the cost estimate of plans, from the schema alone.
//!
//! A store of 10 000 cells x 2 048 features (tiles of 4 096 x 1 024: 3 cell blocks, 2
//! feature blocks), one `uint32` layer of 2 000 000 entries. Checks the scan's bytes and
//! memory by hand, the passes over the store (statistics passes re-stream from the scan, a
//! shared sub-plan once, a final pass only for what is read from the stream), what
//! nodes keep in memory, blocks in flight and blocks split to fewer cells (task 5.5), the
//! executor's held block and pool (5.5), saturation and the text form. The fixture
//! check against measured memory is `crates/cytoplex-exec/tests/estimate_fixtures.rs`.
#![allow(clippy::unwrap_used)]

use std::num::NonZeroU64;
use std::sync::Arc;

use cytoplex_core::{AtlasSchema, CellExpr, FeatureExpr, FeatureIds};
use cytoplex_plan::{
    ASSUMED_CATEGORY_BYTES, ASSUMED_NNZ_CHUNK_SIZE, ASSUMED_NNZ_SHARD_SIZE, ASSUMED_STRING_BYTES,
    CostEstimate, DeviceRequest, H5AD_CHUNK_BYTES, HDF5_LIBRARY_BYTES, HELD_BLOCK_BYTES, HvgFlavor,
    Member, Metacells, Metric, NeighborSearch, Neighbors, OptimizeOptions, Output,
    PCA_MAX_POWER_ITERATIONS, PhysicalOptions, Plan, Scrublet, Sink, pca_basis_columns,
    physical_plan,
};

const N_CELLS: u64 = 10_000;
const N_FEATURES: u64 = 2_048;

fn schema_json(n_cells: u64, n_features: u64, nnz: u64) -> String {
    format!(
        r#"{{
  "n_cells": {n_cells},
  "n_features": {n_features},
  "tiling": {{"cell_block_size": 4096, "feature_block_size": 1024}},
  "cells": {{"columns": [
    {{"name": "cell_id", "dtype": "String"}},
    {{"name": "score", "dtype": "Int32"}}
  ]}},
  "features": {{"columns": [{{"name": "feature_id", "dtype": "String"}}]}},
  "layers": [{{"name": "counts", "dtype": "uint32", "nnz": {nnz}}}],
  "embeddings": [],
  "graphs": []
}}"#
    )
}

fn scan_of(n_cells: u64, n_features: u64, nnz: u64) -> Arc<Plan> {
    let schema: AtlasSchema = serde_json::from_str(&schema_json(n_cells, n_features, nnz)).unwrap();
    let features: Vec<String> = (0..n_features)
        .map(|feature| format!("G{feature}"))
        .collect();
    Plan::scan("estimate.cpx", schema, FeatureIds::new(features))
}

fn scan() -> Arc<Plan> {
    scan_of(N_CELLS, N_FEATURES, 2_000_000)
}

/// The store read on every pass (held inputs as the default holds them): the models
/// below; the held store (task 12.10) has tests of its own.
fn store_read_each_pass() -> PhysicalOptions {
    PhysicalOptions {
        hold_store_bytes: 0,
        ..PhysicalOptions::default()
    }
}

fn estimate(outputs: &[Output]) -> CostEstimate {
    physical_plan(outputs, OptimizeOptions::ALL, store_read_each_pass()).estimate()
}

/// The estimate with the default options: the store held when read more than once.
fn estimate_default(outputs: &[Output]) -> CostEstimate {
    physical_plan(outputs, OptimizeOptions::ALL, PhysicalOptions::default()).estimate()
}

fn estimate_all(plan: &Arc<Plan>) -> CostEstimate {
    estimate(&[Output::all(plan)])
}

/// The estimate with every statistics pass streamed from the store (no held inputs,
/// task 5.12).
fn estimate_streamed(outputs: &[Output]) -> CostEstimate {
    let options = PhysicalOptions {
        hold_inputs: false,
        ..PhysicalOptions::default()
    };
    physical_plan(outputs, OptimizeOptions::ALL, options).estimate()
}

/// Bytes one pass over `counts` reads: entries, the `indptr` of 6 tiles, `tile_offsets`.
const PASS_BYTES: u64 = 2_000_000 * 8 + 6 * 4_097 * 4 + 7 * 8;

/// The scan's block, per block in flight: a full block holds 819 200 entries on average
/// (2 000 000 x 4 096 / 10 000). Its 2 tiles are `2 x 4 097 x 4 + 819 200 x 8` bytes;
/// joining them adds the row positions (`4 096 x 4`), the `indptr` (`4 097 x 8`) and
/// `indices`/`data`, allocated once at their size (issue #69), more than reading
/// (tiles + `2 x 2 x 65 536 x 4`).
const SCAN_BLOCK: u64 = (2 * 4_097 * 4 + 819_200 * 8) + 4_096 * 4 + 4_097 * 8 + 819_200 * 8;

/// The scan's last block (task 5.21): 10 000 cells leave 1 808 rows for the third
/// block, 361 600 entries on average. Its tiles are `2 x 4 097 x 4 + 361 600 x 8`
/// bytes; joining them adds the row positions (`1 808 x 4`), the `indptr` (`1 809 x 8`)
/// and `indices`/`data` in a full block's pooled buffers (`819 200 x (4 + 4)`), more than reading (tiles + `2 x 2 x 65 536 x 4`).
const LAST_READ: u64 = (2 * 4_097 * 4 + 361_600 * 8) + 1_808 * 4 + 1_809 * 8 + 819_200 * 8;

/// A joined block of `counts` (or one mapped from it) as the consumer holds it and the
/// pool keeps it: `indices`, values and `indptr`.
const HELD_BLOCK: u64 = 819_200 * 8 + 4_097 * 8;

/// The spare room of `buffers` pooled buffers of `block` bytes, which grow for a block above
/// the mean (issue #69): a quarter of each.
const fn spare(buffers: u64, block: u64) -> u64 {
    buffers * block / 4
}

/// What a run with these heap bytes adds to the process (issue #2, the module doc's
/// "Memory of the process"): what a memory limit has to hold.
fn process_bytes(blocks: u64, writer: u64, resident: u64) -> u64 {
    2 * blocks + 2 * writer + (resident * 115).div_ceil(100) + 10_000_000
}

/// What the store writer holds for `counts` when its cell blocks hold `entries` (issue #2):
/// the gathered cell block, a shard, writing it (`uint16` indices, then compressed chunks),
/// an `indptr` shard twice, and the 7 `tile_offsets`.
const fn zarr_writer(entries: u64) -> u64 {
    entries * 8 + 4_097 * 8 + (1 << 20) * 8 + (1 << 20) * 10 + 2 * 2 * 4_097 * 4 + 7 * 8
}

/// The cell table in memory (task 5.10): `cell_id` at the assumed 40 bytes a `String`
/// value, `score` 4 bytes a value.
const CELL_TABLE: u64 = N_CELLS * 40 + N_CELLS * 4;

/// The feature table in memory: `feature_id` at 40 bytes a value.
const FEATURE_TABLE: u64 = N_FEATURES * 40;

/// What an `.h5ad` sink of `counts` holds (issue #2): a chunk of each array of the layer,
/// the HDF5 library, and its copy of both tables.
const H5AD_WRITER: u64 = 3 * H5AD_CHUNK_BYTES + HDF5_LIBRARY_BYTES + CELL_TABLE + FEATURE_TABLE;

#[test]
fn a_scan_read_whole() {
    let estimate = estimate_all(&scan());
    assert_eq!(estimate.passes(), 1);
    assert_eq!(estimate.bytes_read(), PASS_BYTES);
    // Two blocks in flight (the default), and `tile_offsets` (7 values) held.
    assert_eq!(estimate.block_memory(), 2 * SCAN_BLOCK);
    assert_eq!(estimate.resident_memory(), 7 * 8);
    assert_eq!(estimate.peak_memory(), 2 * SCAN_BLOCK + 56);
    assert_eq!(estimate.device(), DeviceRequest::Cpu);
    assert_eq!(
        estimate.to_string(),
        format!(
            "passes=1 bytes_read={PASS_BYTES} peak_memory={} device=cpu",
            process_bytes(2 * SCAN_BLOCK, 0, 56)
        )
    );
}

#[test]
fn blocks_in_flight_scale_the_blocks_up_to_the_cell_blocks() {
    let plan = scan();
    let with = |blocks: u64| {
        let options = PhysicalOptions {
            blocks_in_flight: NonZeroU64::new(blocks).unwrap(),
            ..PhysicalOptions::default()
        };
        plan.physical(options).estimate()
    };
    // One block in flight over 3: while the last is read, the consumer holds the one
    // before, and the read takes the first's buffers back from the pool (task 5.18).
    // Both blocks' buffers may have grown.
    assert_eq!(
        with(1).block_memory(),
        SCAN_BLOCK + HELD_BLOCK + spare(2, HELD_BLOCK)
    );
    assert_eq!(with(3).block_memory(), 3 * SCAN_BLOCK);
    // Only 3 cell blocks exist.
    assert_eq!(with(8).block_memory(), 3 * SCAN_BLOCK);
    assert_eq!(with(8).bytes_read(), PASS_BYTES);
}

/// Task 5.13: a run holds one block in flight per thread; under a memory limit the fit
/// starts there and halves them.
#[test]
fn a_run_holds_one_block_in_flight_per_thread() {
    use std::num::NonZeroUsize;

    use cytoplex_plan::{MemoryLimit, PhysicalPlan};

    let threads =
        |threads: usize| PhysicalOptions::for_threads(NonZeroUsize::new(threads).unwrap());
    assert_eq!(threads(1).blocks_in_flight.get(), 1);
    assert_eq!(threads(10).blocks_in_flight.get(), 10);
    assert_eq!(
        PhysicalOptions {
            blocks_in_flight: PhysicalOptions::default().blocks_in_flight,
            store_blocks_in_flight: None,
            ..threads(10)
        },
        PhysicalOptions::default()
    );
    // usize::MAX threads saturate (u64 is as wide on every target cytoplex builds for).
    assert_eq!(threads(usize::MAX).blocks_in_flight.get(), u64::MAX);
    let plan = scan();
    // 2 threads build the default's plan.
    assert_eq!(
        plan.physical(threads(2)).estimate(),
        plan.physical(PhysicalOptions::default()).estimate()
    );
    // A limit with room for two full blocks only: halved from 8 (8, 4, 2) to 2, the
    // blocks kept whole.
    let fits_two = process_bytes(2 * SCAN_BLOCK, 0, 56);
    let fitted = PhysicalPlan::within_memory_limit(
        plan.optimize(),
        threads(8),
        MemoryLimit::new(NonZeroU64::new(fits_two).unwrap()),
        0,
    )
    .unwrap();
    assert_eq!(fitted.options().blocks_in_flight.get(), 2);
    assert_eq!(fitted.estimate().peak_memory(), 2 * SCAN_BLOCK + 56);
    assert_eq!(fitted.estimate().process_memory(), fits_two);
    // From 3 threads too (3, 2, 1: not halved to 1, which would lose a block).
    let fitted = PhysicalPlan::within_memory_limit(
        plan.optimize(),
        threads(3),
        MemoryLimit::new(NonZeroU64::new(fits_two).unwrap()),
        0,
    )
    .unwrap();
    assert_eq!(fitted.options().blocks_in_flight.get(), 2);
    assert_eq!(
        fitted.options().max_block_cells,
        Some(NonZeroU64::new(4_096).unwrap())
    );
    // A limit the threads' blocks fit leaves them as they are.
    let roomy = PhysicalPlan::within_memory_limit(
        plan.optimize(),
        threads(3),
        MemoryLimit::new(NonZeroU64::new(u64::MAX).unwrap()),
        0,
    )
    .unwrap();
    assert_eq!(roomy.options(), threads(3));
}

/// Task 5.14: on more threads than 2 a run's blocks shrink so the cells in flight stay
/// those of 2 store cell blocks; a memory limit's fit still starts from the store's.
#[test]
fn many_threads_share_two_cell_blocks() {
    use std::num::NonZeroUsize;

    use cytoplex_plan::{Blocks, MemoryLimit, PhysicalPlan};

    let threads =
        |threads: usize| PhysicalOptions::for_threads(NonZeroUsize::new(threads).unwrap());
    let scan_cells =
        |options: PhysicalOptions| match scan().physical(options).executions()[0].blocks() {
            Blocks::Cells(cells) => cells,
            blocks => panic!("a scan streams, got {blocks:?}"),
        };
    // ceil(2 x 4096 / threads), the store's 4096 on 1 and 2 threads.
    for (count, cells) in [(1, 4_096), (2, 4_096), (3, 2_731), (4, 2_048), (10, 820)] {
        assert_eq!(scan_cells(threads(count)), cells, "{count} threads");
    }
    // At least 1 cell, however many threads.
    assert_eq!(scan_cells(threads(100_000)), 1);
    assert_eq!(scan_cells(threads(usize::MAX)), 1);
    // A smaller max_block_cells wins; without the share the store's blocks stay.
    let capped = PhysicalOptions {
        max_block_cells: NonZeroU64::new(500),
        ..threads(4)
    };
    assert_eq!(scan_cells(capped), 500);
    let unshared = PhysicalOptions {
        store_blocks_in_flight: None,
        ..threads(10)
    };
    assert_eq!(scan_cells(unshared), 4_096);
    // A limit with room for 2 full blocks: the fit's candidates are the store's
    // blocks, as before the share (5.13's 2 blocks in flight of 4096 cells).
    let fits_two = process_bytes(2 * SCAN_BLOCK, 0, 56);
    let fitted = PhysicalPlan::within_memory_limit(
        scan().optimize(),
        threads(8),
        MemoryLimit::new(NonZeroU64::new(fits_two).unwrap()),
        0,
    )
    .unwrap();
    assert!(fitted.estimate().process_memory() <= fits_two);
    let roomy = PhysicalPlan::within_memory_limit(
        scan().optimize(),
        threads(10),
        MemoryLimit::new(NonZeroU64::new(u64::MAX).unwrap()),
        0,
    )
    .unwrap();
    assert_eq!(roomy.options(), threads(10));
    assert_eq!(roomy.executions()[0].blocks(), Blocks::Cells(820));
    // The parts are cut from whole reads: every pass reads what 2 threads read
    // (each tile's indptr once), whatever the threads.
    let plan = scan();
    assert_eq!(
        plan.physical(threads(10)).estimate().bytes_read(),
        PASS_BYTES
    );
    assert_eq!(
        plan.physical(threads(3)).estimate().bytes_read(),
        PASS_BYTES
    );
}

#[test]
fn split_blocks_hold_fewer_cells() {
    let plan = scan();
    let with = |cells: u64| {
        let options = PhysicalOptions {
            blocks_in_flight: NonZeroU64::new(1).unwrap(),
            max_block_cells: NonZeroU64::new(cells),
            ..PhysicalOptions::default()
        };
        plan.physical(options).estimate()
    };
    // More than C cells is C.
    assert_eq!(with(10_000), with(4_096));
    // 1 024 cells: 204 800 entries a block (2 000 000 x 1 024 / 10 000), its 2 tiles
    // with their whole `indptr`, joined into as many entries (more than reading them,
    // decoding a 65 536-entry chunk of `indices` and `data` per tile).
    let tiles = 2 * 4_097 * 4 + 204_800 * 8;
    let joining = tiles + 1_024 * 4 + 1_025 * 8 + 204_800 * 8;
    let reading = tiles + 2 * 2 * 65_536 * 4;
    assert!(joining > reading);
    let held = 204_800 * 8 + 1_025 * 8;
    let small = with(1_024);
    // 12 blocks (3 cell blocks of 4 parts): the consumer's block; the read takes the
    // pool's buffers (task 5.18: the stream allocates 2 blocks' buffers, no more).
    assert_eq!(small.block_memory(), joining + held + spare(2, held));
    // Each block reads its tiles' whole `indptr`: 4 x the indptr bytes of whole blocks.
    assert_eq!(
        small.bytes_read(),
        2_000_000 * 8 + 4 * 6 * 4_097 * 4 + 7 * 8
    );
    assert_eq!(small.resident_memory(), with(4_096).resident_memory());
}

#[test]
fn a_tiny_store_needs_the_memory_to_open_its_layer() {
    // 10 entries: the blocks are smaller than one decoded `tile_offsets` chunk and
    // its copy (2 x 65 536 x 8 bytes), which opening the layer holds for a moment.
    let estimate = estimate_all(&scan_of(5, 4, 10));
    assert_eq!(estimate.block_memory(), 2 * 65_536 * 8);
}

#[test]
fn statistics_passes_stream_again_and_a_final_pass_reads_the_layers() {
    let normalized = scan()
        .normalize_total(None, Some("counts"), "normalized")
        .unwrap()
        .log1p(Some("normalized"), "log1p")
        .unwrap();
    let pca = normalized.pca(Some("log1p"), "X_pca", 50, 0, None).unwrap();
    let pca_passes = 2 + PCA_MAX_POWER_ITERATIONS;
    // Streamed: median 1 statistics pass; PCA's; then one pass delivers the layers.
    let all = estimate_streamed(&[Output::all(&pca)]);
    assert_eq!(all.passes(), 1 + pca_passes + 1);
    assert_eq!(all.passes_saved(), 0);
    assert_eq!(all.held_memory(), 0);
    assert_eq!(all.bytes_read(), u64::from(all.passes()) * PASS_BYTES);
    // Reading only the embedding needs no final pass.
    let embedding_output = [Output::members(&pca, [Member::Embedding("X_pca".into())]).unwrap()];
    assert_eq!(
        estimate_streamed(&embedding_output).passes(),
        1 + pca_passes
    );
    // Held (task 5.12, the default): PCA reads its input once and saves the rest.
    let held = estimate_all(&pca);
    assert_eq!(held.passes(), 1 + 1 + 1);
    assert_eq!(held.passes_saved(), pca_passes - 1);
    assert_eq!(held.bytes_read(), 3 * PASS_BYTES);
    assert_eq!(estimate(&embedding_output).passes(), 1 + 1);
    // The same without fusion: the passes do not depend on the rules.
    let unfused = physical_plan(
        &[Output::all(&pca)],
        OptimizeOptions::NONE,
        store_read_each_pass(),
    )
    .estimate();
    assert_eq!(unfused.passes(), held.passes());
}

#[test]
fn a_held_store_reads_the_store_once_and_is_resident() {
    // Task 12.10: median 1 statistics pass, PCA's held input read once, the final pass:
    // 3 passes over the store, held in the scan as read: `counts`' entries (`uint32`
    // values, `u32` indices), 8 bytes a cell of `indptr` and of table position, and
    // per block (3) the held block's overhead.
    let normalized = scan()
        .normalize_total(None, Some("counts"), "normalized")
        .unwrap()
        .log1p(Some("normalized"), "log1p")
        .unwrap();
    let pca = normalized.pca(Some("log1p"), "X_pca", 50, 0, None).unwrap();
    let output = [Output::all(&pca)];
    let each_pass = estimate(&output);
    let held = estimate_default(&output);
    let store_bytes = 2_000_000 * 8 + N_CELLS * 8 + 3 * HELD_BLOCK_BYTES + N_CELLS * 8;
    assert_eq!(held.passes(), 1);
    assert_eq!(held.passes_saved(), each_pass.passes_saved() + 2);
    assert_eq!(held.bytes_read(), PASS_BYTES);
    assert_eq!(held.held_memory(), each_pass.held_memory() + store_bytes);
    assert_eq!(
        held.resident_memory(),
        each_pass.resident_memory() + store_bytes
    );
    assert_eq!(held.block_memory(), each_pass.block_memory());
    // Above the cap, or with held inputs off, the store is read on every pass.
    for options in [
        PhysicalOptions {
            hold_store_bytes: store_bytes - 1,
            ..PhysicalOptions::default()
        },
        PhysicalOptions {
            hold_inputs: false,
            ..PhysicalOptions::default()
        },
    ] {
        let plan = physical_plan(&output, OptimizeOptions::ALL, options);
        assert!(!plan.executions()[0].holds_input());
        assert!(plan.estimate().passes() > 1);
    }
    let at_cap = PhysicalOptions {
        hold_store_bytes: store_bytes,
        ..PhysicalOptions::default()
    };
    assert!(physical_plan(&output, OptimizeOptions::ALL, at_cap).executions()[0].holds_input());
    // One pass over the store holds nothing.
    let one_pass = estimate_default(&[Output::all(&scan())]);
    assert_eq!((one_pass.passes(), one_pass.held_memory()), (1, 0));
}

/// `select("X_pca:0")`: the column's stream carries no layer, so the plan passes over the
/// store once and does not hold it beside the PCA's input.
#[test]
fn a_column_of_an_embedding_does_not_hold_the_store() {
    let pca = scan().pca(Some("counts"), "X_pca", 50, 0, None).unwrap();
    let embedding = [Output::members(&pca, [Member::Embedding("X_pca".into())]).unwrap()];
    let selected = pca
        .with_cells([("first".to_owned(), CellExpr::embedding("X_pca", 0))])
        .unwrap();
    let column = [Output::members(&selected, [Member::CellColumn("first".into())]).unwrap()];
    let (embedding, column) = (estimate_default(&embedding), estimate_default(&column));
    assert_eq!(column.passes(), 1);
    assert_eq!(column.passes_saved(), embedding.passes_saved());
    assert_eq!(column.held_memory(), embedding.held_memory());
    assert_eq!(column.bytes_read(), PASS_BYTES);
}

#[test]
fn a_held_input_is_resident_and_saves_passes() {
    // PCA over `counts` (task 5.12): it holds the layer's entries (`uint32` values and
    // `u32` indices), each cell's `indptr` entry and position, and per block (3) the
    // held block's overhead, on top of everything streaming it holds.
    let pca = scan().pca(Some("counts"), "X_pca", 50, 0, None).unwrap();
    let output = [Output::members(&pca, [Member::Embedding("X_pca".into())]).unwrap()];
    let held = estimate(&output);
    let streamed = estimate_streamed(&output);
    let held_bytes = 2_000_000 * 8 + N_CELLS * 16 + 3 * HELD_BLOCK_BYTES;
    assert_eq!(held.held_memory(), held_bytes);
    assert_eq!(
        held.resident_memory(),
        streamed.resident_memory() + held_bytes
    );
    assert_eq!(held.block_memory(), streamed.block_memory());
    assert_eq!(held.passes(), 1);
    assert_eq!(held.passes_saved(), 1 + PCA_MAX_POWER_ITERATIONS);
    // A node with one statistics pass has none to save and holds nothing.
    let scaled = scan().scale(Some("counts"), "scaled", false, None).unwrap();
    let scale = estimate_all(&scaled);
    assert_eq!(scale.held_memory(), 0);
    assert_eq!(scale.passes_saved(), 0);
    assert_eq!(scale.passes(), 2);
}

#[test]
fn a_shared_sub_plan_makes_its_passes_once() {
    let normalized = scan()
        .normalize_total(None, Some("counts"), "normalized")
        .unwrap();
    let hvg = normalized
        .highly_variable_genes(Some("normalized"), HvgFlavor::SeuratV3, Some(100), None)
        .unwrap();
    let pca = normalized
        .pca(Some("normalized"), "X_pca", 10, 0, None)
        .unwrap();
    let outputs = [
        Output::members(&hvg, [Member::FeatureColumn("highly_variable".into())]).unwrap(),
        Output::members(&pca, [Member::Embedding("X_pca".into())]).unwrap(),
    ];
    // Median 1 (once), seurat_v3 2, PCA 2 + its iterations; nothing read from the stream.
    assert_eq!(
        estimate_streamed(&outputs).passes(),
        1 + 2 + 2 + PCA_MAX_POWER_ITERATIONS
    );
    // Held (task 5.12): seurat_v3 and PCA read their input once each.
    let held = estimate(&outputs);
    assert_eq!(held.passes(), 1 + 1 + 1);
    assert_eq!(held.passes_saved(), 1 + 1 + PCA_MAX_POWER_ITERATIONS);
}

#[test]
fn metadata_only_plans_read_no_matrix() {
    let plan = scan()
        .with_cells([("twice".to_owned(), CellExpr::column("score"))])
        .unwrap();
    let estimate =
        estimate(&[Output::members(&plan, [Member::CellColumn("twice".into())]).unwrap()]);
    assert_eq!(estimate.passes(), 0);
    assert_eq!(estimate.bytes_read(), 0);
    // The scan reads no layer: no blocks, no `tile_offsets`. The executor reads the
    // cell table (task 5.10), half again its largest column (`cell_id`) for a moment,
    // and holds it and the column.
    assert_eq!(estimate.block_memory(), N_CELLS * 40 * 3 / 2);
    assert_eq!(estimate.resident_memory(), N_CELLS * 4 + CELL_TABLE);
}

/// Issue 4: labels have an `Enum` dtype but no category count, and the step that computes
/// them holds a position and a label per cell (16 bytes), not a 4-byte code.
#[test]
fn computed_labels_hold_a_position_and_a_label_per_cell() {
    let schema = schema_json(N_CELLS, N_FEATURES, 2_000_000).replace(
        r#""embeddings": []"#,
        r#""embeddings": [{"name": "pca", "axis": "cells", "width": 3, "dtype": "float32"}]"#,
    );
    let features: Vec<String> = (0..N_FEATURES)
        .map(|feature| format!("G{feature}"))
        .collect();
    let labelled = Plan::scan(
        "estimate.cpx",
        serde_json::from_str(&schema).unwrap(),
        FeatureIds::new(features),
    )
    .metacells(Metacells {
        embedding: "pca".to_owned(),
        n_components: None,
        n_metacells: 4,
        epochs: 2,
        seed: 0,
        into: "label".to_owned(),
    })
    .unwrap();
    let copied = labelled
        .with_cells([("copy".to_owned(), CellExpr::column("label"))])
        .unwrap();
    let resident = |plan: &Arc<Plan>, columns: &[&str]| {
        let members = columns
            .iter()
            .map(|&name| Member::CellColumn(name.to_owned()));
        estimate(&[Output::members(plan, members).unwrap()]).resident_memory()
    };
    assert_eq!(
        resident(&copied, &["label", "copy"]) - resident(&labelled, &["label"]),
        N_CELLS * 16 + CELL_TABLE,
        "the copy, and the cell table `with_cells` reads"
    );
}

#[test]
fn a_column_computed_in_the_stream_needs_a_final_pass() {
    let plan = scan()
        .with_cells([(
            "cd3".to_owned(),
            CellExpr::feature_values(Some("counts".to_owned()), "G1"),
        )])
        .unwrap();
    let estimate = estimate(&[Output::members(&plan, [Member::CellColumn("cd3".into())]).unwrap()]);
    assert_eq!(estimate.passes(), 1);
    assert_eq!(estimate.bytes_read(), PASS_BYTES);
}

#[test]
fn nodes_writing_layers_hold_an_output_block() {
    let base = estimate_all(&scan()).block_memory();
    assert_eq!(base, 2 * SCAN_BLOCK);
    let log1p = estimate_all(&scan().log1p(Some("counts"), "log1p").unwrap()).block_memory();
    // The output block (`float32` values and `u32` indices of a mean block and its
    // `indptr`) is held with the joined block, less than reading it; but while the last
    // block is read the consumer holds a block of both layers and the pool keeps one
    // buffer: of the 4 the first window allocated, the consumer holds 2 and the last
    // block's `log1p` takes one back (task 5.10). The last block holds 1 808 cells,
    // read at its own rows (task 5.21).
    const { assert!(HELD_BLOCK + 819_200 * 8 + 4_097 * 8 < SCAN_BLOCK) };
    assert_eq!(log1p, LAST_READ + 3 * HELD_BLOCK + spare(4, HELD_BLOCK));
    // Centred `scale` is dense: every feature of every row, with the joined block.
    let scaled = estimate_all(&scan().scale(Some("counts"), "scaled", true, None).unwrap());
    let dense = 4_096 * N_FEATURES * 8 + 4_097 * 8;
    assert!(HELD_BLOCK + dense > SCAN_BLOCK);
    // While the last block (1 808 cells, task 5.21) is read: its tiles, the consumer's
    // block of both layers, the pool's other buffer (at
    // most `dense`), and the read's buffer taken from the pool, which may be the dense
    // one the consumer gave back last (task 5.18: `dense` instead of `HELD_BLOCK`).
    assert_eq!(
        scaled.block_memory(),
        LAST_READ - HELD_BLOCK + dense + (HELD_BLOCK + dense) + dense + spare(4, dense)
    );
    // Its statistics: a mean and a variance per feature, and while its statistics pass
    // runs, the same per leaf of its reduction (task 5.6): 2 blocks in flight and the
    // tree's subtrees over 3 blocks (log2(3) + 1 = 2).
    assert_eq!(scaled.resident_memory() - 56, N_FEATURES * 16 * (1 + 2 + 2));
}

#[test]
fn a_layer_no_later_step_reads_is_not_carried() {
    // Task 5.16: `log1p` of counts, then a feature filter (it copies the layers a block
    // carries). An output reading only `log1p` drops `counts` after the map, so the
    // feature filter copies one layer; reading both, it copies both.
    let plan = scan()
        .log1p(Some("counts"), "log1p")
        .unwrap()
        .filter_features(
            &FeatureExpr::column("feature_id")
                .str(cytoplex_core::StrFunction::StartsWith("G1".to_owned()))
                .unwrap(),
        )
        .unwrap();
    let reading = |layers: &[&str]| {
        let members = layers
            .iter()
            .map(|layer| Member::Layer((*layer).to_owned()));
        estimate(&[Output::members(&plan, members).unwrap()]).block_memory()
    };
    let log1p_only = reading(&["log1p"]);
    let both = reading(&["counts", "log1p"]);
    assert!(log1p_only < both, "{log1p_only} vs {both}");
    // Per block in flight, at least the copy of `counts` the feature filter does not make.
    let filtered_entries = 819_200 * 1_111 / N_FEATURES;
    assert!(
        both - log1p_only >= 2 * filtered_entries,
        "{log1p_only} vs {both}"
    );
}

#[test]
fn in_memory_members_and_statistics_are_resident() {
    let pca = scan().pca(Some("counts"), "X_pca", 50, 0, None).unwrap();
    // Streamed, so nothing is held (task 5.12: `a_held_input_is_resident_and_saves_passes`).
    let pca_estimate =
        estimate_streamed(&[Output::members(&pca, [Member::Embedding("X_pca".into())]).unwrap()]);
    let embeddings = N_CELLS * 50 * 4 + N_FEATURES * 50 * 4;
    // Held while its passes run: its Krylov basis at the widest it gets (issue #69: 60
    // columns a block, 6 blocks up to the first check, or the 240 a check keeps and 2
    // blocks more) and the means.
    let columns = 50 + 10;
    let basis = 6 * columns;
    assert_eq!(basis, pca_basis_columns(columns, N_FEATURES));
    assert_eq!(
        pca_estimate.resident_memory(),
        56 + embeddings + N_FEATURES * (basis + 1) * 8
    );
    // Allocated and freed by each pass, beside the blocks: a check's compressed basis and
    // next block, the covariance on the basis with its eigendecomposition; per leaf of a
    // pass (2 blocks in flight and 2 subtrees, as `scale` above) the product and the
    // feature sums; and per block in flight the projected rows of a cell block.
    let passing = (N_FEATURES * (240 + columns) + 6 * basis * basis) * 8
        + N_FEATURES * (columns * 8 + 16) * (2 + 2)
        + 2 * 4_096 * (columns * 8 + 16);
    assert_eq!(
        pca_estimate.block_memory(),
        estimate_all(&scan()).block_memory() + passing
    );

    let neighbors = pca
        .neighbors(Neighbors {
            embedding: "X_pca".to_owned(),
            n_components: None,
            n_neighbors: 15,
            metric: Metric::Euclidean,
            search: NeighborSearch::Exact,
            seed: 0,
            key: None,
        })
        .unwrap();
    let graphs =
        estimate_streamed(&[
            Output::members(&neighbors, [Member::Graph("connectivities".into())]).unwrap(),
        ]);
    let distances = neighbors.output_schema().graph("distances").unwrap().nnz;
    let connectivities = neighbors
        .output_schema()
        .graph("connectivities")
        .unwrap()
        .nnz;
    let graph_bytes = (distances + connectivities) * 8 + 2 * (N_CELLS + 1) * 8;
    assert_eq!(
        graphs.resident_memory(),
        pca_estimate.resident_memory() + graph_bytes
    );
}

#[test]
fn a_pca_basis_is_priced_at_the_columns_a_check_leaves() {
    // Few components: what a check keeps and two blocks more.
    assert_eq!(pca_basis_columns(20, 20_000), 240 + 2 * 20);
    // From 60 columns a block a check keeps 4 of them, and 6 come before the first.
    assert_eq!(pca_basis_columns(60, 20_000), 360);
    assert_eq!(pca_basis_columns(110, 20_000), 6 * 110);
    // Never more than the features.
    assert_eq!(pca_basis_columns(60, 100), 100);
    assert_eq!(pca_basis_columns(u64::MAX, 100), 100);
}

/// Issue #69: 10,000 cells x 20,000 features at 2,500 a cell. The run took 786 MB and a
/// limit of 1 GB was refused.
#[test]
fn a_pca_over_many_features_fits_one_gigabyte() {
    use std::num::NonZeroUsize;

    use cytoplex_plan::{MemoryLimit, PhysicalPlan};

    let normalized = scan_of(10_000, 20_000, 25_000_000)
        .normalize_total(None, Some("counts"), "normalized")
        .unwrap()
        .log1p(Some("normalized"), "log1p")
        .unwrap();
    let pca = normalized.pca(Some("log1p"), "X_pca", 50, 0, None).unwrap();
    let plan = PhysicalPlan::within_memory_limit(
        pca.optimize(),
        PhysicalOptions::for_threads(NonZeroUsize::new(2).unwrap()),
        MemoryLimit::new(NonZeroU64::new(1_000_000_000).unwrap()),
        0,
    )
    .unwrap();
    assert!(plan.estimate().process_memory() <= 1_000_000_000);
}

/// Issue #69: a sink's writer starts once the passes are done, so a plan's peak holds the
/// larger of what the two take, not both.
#[test]
fn a_writer_is_not_priced_beside_the_passes() {
    let sink = |plan: &Arc<Plan>| {
        let path = "out.cpx".to_owned();
        estimate(&[Output::all(&plan.sink(Sink::Zarr { path }).unwrap())])
    };
    let pca = scan().pca(Some("counts"), "X_pca", 50, 0, None).unwrap();
    let (alone, written) = (estimate_all(&pca), sink(&pca));
    // On this store the writer takes more: nothing of the passes is left in the sum.
    assert!(written.writer_memory() > 0);
    assert!(written.process_memory() > alone.process_memory());
    assert_eq!(
        written.block_memory(),
        estimate_all(&scan()).block_memory(),
        "{written}"
    );
    // The passes of a PCA over ten times the features take more.
    let wide = scan_of(N_CELLS, 10 * N_FEATURES, 2_000_000);
    let wide = wide.pca(Some("counts"), "X_pca", 50, 0, None).unwrap();
    assert_eq!(sink(&wide).writer_memory(), 0);
    assert!(sink(&wide).process_memory() >= estimate_all(&wide).process_memory());
}

#[test]
fn sinks_hold_their_buffers() {
    let base = estimate_all(&scan());
    assert_eq!(base.writer_memory(), 0);
    let zarr = scan()
        .sink(Sink::Zarr {
            path: "out.cpx".to_owned(),
        })
        .unwrap();
    let zarr = estimate_all(&zarr);
    assert_eq!(zarr.writer_memory(), zarr_writer(819_200));
    assert_eq!(zarr.block_memory(), base.block_memory());
    // The sink writes both tables.
    assert_eq!(
        zarr.resident_memory(),
        base.resident_memory() + CELL_TABLE + FEATURE_TABLE
    );
    assert_eq!(
        zarr.peak_memory(),
        zarr.block_memory() + zarr.writer_memory() + zarr.resident_memory()
    );
    assert_eq!(
        zarr.process_memory(),
        process_bytes(
            zarr.block_memory(),
            zarr.writer_memory(),
            zarr.resident_memory()
        )
    );
    let h5ad = scan()
        .sink(Sink::H5ad {
            path: "out.h5ad".to_owned(),
        })
        .unwrap();
    // Positions widened to 8 bytes, per block in flight, held with the joined block:
    // less than reading it.
    const { assert!(HELD_BLOCK + 819_200 * 8 < SCAN_BLOCK) };
    let h5ad = estimate_all(&h5ad);
    assert_eq!(h5ad.block_memory(), base.block_memory());
    assert_eq!(h5ad.writer_memory(), H5AD_WRITER);
}

/// Issue #2: a sink copies the stored embeddings and graphs: each as read and as written,
/// and the largest once more. What its output does not read it does not write, nor hold.
#[test]
fn a_sink_holds_the_members_it_writes() {
    let mut schema: AtlasSchema =
        serde_json::from_str(&schema_json(N_CELLS, N_FEATURES, 2_000_000)).unwrap();
    schema.embeddings = serde_json::from_str(
        r#"[{"name": "X_pca", "axis": "cells", "width": 50, "dtype": "float32"}]"#,
    )
    .unwrap();
    schema.graphs = serde_json::from_str(
        r#"[{"name": "distances", "axis": "cells", "dtype": "float32", "nnz": 150000}]"#,
    )
    .unwrap();
    let features: Vec<String> = (0..N_FEATURES)
        .map(|feature| format!("G{feature}"))
        .collect();
    let plan = Plan::scan("members.cpx", schema, FeatureIds::new(features));
    let embedding = N_CELLS * 50 * 4;
    let graph = 150_000 * 8 + (N_CELLS + 1) * 8;
    let zarr = Sink::Zarr {
        path: "out.cpx".to_owned(),
    };
    let h5ad = Sink::H5ad {
        path: "out.h5ad".to_owned(),
    };
    for (sink, writer) in [(&zarr, zarr_writer(819_200)), (&h5ad, H5AD_WRITER)] {
        let estimate = estimate_all(&plan.sink(sink.clone()).unwrap());
        assert_eq!(
            estimate.writer_memory(),
            writer + 2 * (embedding + graph) + embedding
        );
    }
    // A terminal reading one member back writes that one alone.
    let sink = plan.sink(zarr).unwrap();
    let one = |member| estimate(&[Output::members(&sink, [member]).unwrap()]).writer_memory();
    assert_eq!(one(Member::Embedding("X_pca".to_owned())), 3 * embedding);
    assert_eq!(one(Member::Graph("distances".to_owned())), 3 * graph);
    assert_eq!(
        one(Member::Layer("counts".to_owned())),
        zarr_writer(819_200)
    );
}

/// Issue #2: positions that may not fit `int32` send an `.h5ad` sink through a temporary
/// store, whose writer is held too.
#[test]
fn a_huge_h5ad_layer_holds_the_store_writer_too() {
    let plan = scan_of(N_CELLS, N_FEATURES, 1 << 31)
        .sink(Sink::H5ad {
            path: "out.h5ad".to_owned(),
        })
        .unwrap();
    let entries = (1_u64 << 31) * 4_096 / N_CELLS + 1;
    assert_eq!(
        estimate_all(&plan).writer_memory(),
        H5AD_WRITER + zarr_writer(entries)
    );
}

/// Issue #2: a store whose densest cell block holds twice the mean is priced at that
/// block, in the stream and in the writer.
#[test]
fn a_dense_block_is_priced_at_its_own_entries() {
    let sink = scan()
        .sink(Sink::Zarr {
            path: "out.cpx".to_owned(),
        })
        .unwrap();
    let priced = |plan: &Arc<Plan>, densest_block_percent: u64| {
        let options = PhysicalOptions {
            densest_block_percent,
            ..store_read_each_pass()
        };
        plan.physical(options).estimate()
    };
    assert_eq!(PhysicalOptions::default().densest_block_percent, 100);
    let (mean, dense) = (priced(&sink, 100), priced(&sink, 200));
    assert_eq!(mean, estimate_all(&sink));
    assert_eq!(dense.writer_memory(), zarr_writer(2 * 819_200));
    // At least the entries themselves, twice: the tiles and the joined block.
    assert!(dense.block_memory() - mean.block_memory() >= 2 * 2 * 819_200 * 8);
    // What a pass reads and what is held to the end do not depend on the spread.
    assert_eq!(dense.bytes_read(), mean.bytes_read());
    assert_eq!(dense.resident_memory(), mean.resident_memory());
    // A block holds at most the layer's entries, however skewed.
    assert_eq!(
        priced(&sink, u64::MAX).writer_memory(),
        zarr_writer(2_000_000)
    );
}

/// Issue #2: a limit holds the run and what the terminal returns; a byte less is refused
/// with the limit that would do.
#[test]
fn a_limit_holds_the_result_beside_the_run() {
    use cytoplex_plan::{MemoryLimit, PhysicalPlan};

    let fit = |bytes: u64, result: u64| {
        PhysicalPlan::within_memory_limit(
            scan().optimize(),
            PhysicalOptions {
                blocks_in_flight: NonZeroU64::MIN,
                max_block_cells: Some(NonZeroU64::MIN),
                ..store_read_each_pass()
            },
            MemoryLimit::new(NonZeroU64::new(bytes).unwrap()),
            result,
        )
    };
    let alone = fit(u64::MAX, 0).unwrap().estimate().process_memory();
    assert!(fit(alone, 0).is_ok());
    assert!(fit(alone + 5_000, 5_000).is_ok());
    for (bytes, result) in [(alone - 1, 0), (alone + 4_999, 5_000)] {
        let error = fit(bytes, result).unwrap_err();
        assert_eq!(error.code(), "CP-E401");
        assert!(
            error
                .to_string()
                .contains(&format!("at least {} bytes", alone + result)),
            "{error}"
        );
    }
    // A terminal that runs nothing has only its result to hold.
    let limit = MemoryLimit::new(NonZeroU64::new(7_000).unwrap());
    assert!(limit.check(7_000).is_ok());
    assert_eq!(limit.check(7_001).unwrap_err().code(), "CP-E401");
}

/// Issue #2: what each terminal takes to return its data, from the schema alone.
#[test]
fn results_are_priced_at_their_arrays() {
    use cytoplex_core::Axis;
    use cytoplex_plan::Returned;

    const RUN: u64 = 10_000_000;
    let plan = scan().pca(Some("counts"), "X_pca", 50, 0, None).unwrap();
    let layer = 2_000_000 * 8 + (N_CELLS + 1) * 8;
    let counts = || Member::Layer("counts".to_owned());
    let memory = |returned: Returned| returned.memory(&plan);
    assert_eq!(memory(Returned::Member(counts())), 3 * layer + RUN);
    assert_eq!(
        memory(Returned::Dense("counts".to_owned())),
        3 * layer + N_CELLS * N_FEATURES * 4 + RUN
    );
    // A batch twice and six cell blocks (4,096 cells), each at most the whole
    // layer, however dense.
    let mixed = |n_cells: u64, densest_block_percent: u64, mix_blocks: u64| {
        memory(Returned::Batches {
            layer: "counts".to_owned(),
            n_cells,
            densest_block_percent,
            mix_blocks,
        })
    };
    let batches = |n_cells: u64, percent: u64| mixed(n_cells, percent, 0);
    let cells = |rows: u64, percent: u64| {
        let rows = rows.min(N_CELLS);
        let entries = (2_000_000 * rows).div_ceil(N_CELLS) * percent;
        entries.div_ceil(100).min(2_000_000) * 8 + (rows + 1) * 8
    };
    for (n_cells, percent) in [(1, 100), (100, 250), (N_CELLS, 100), (u64::MAX, 900)] {
        assert_eq!(
            batches(n_cells, percent),
            2 * cells(n_cells, percent) + 6 * cells(4_096, percent) + RUN
        );
    }
    // Shuffled ones (issue #36): eight blocks, one and a half times those mixed, the order.
    for mix_blocks in [1, 2, u64::MAX] {
        assert_eq!(
            mixed(100, 100, mix_blocks),
            3 * cells(100, 100)
                + 8 * cells(4_096, 100)
                + (3 * cells(mix_blocks.saturating_mul(4_096), 100)).div_ceil(2)
                + 8 * N_CELLS
                + RUN
        );
    }
    assert_eq!(
        memory(Returned::Member(Member::Embedding("X_pca".to_owned()))),
        3 * N_CELLS * 50 * 4 + RUN
    );
    assert_eq!(memory(Returned::Table(Axis::Cells)), 3 * CELL_TABLE + RUN);
    assert_eq!(
        memory(Returned::Columns(Axis::Features, 2)),
        3 * N_FEATURES * 3 * ASSUMED_STRING_BYTES + RUN
    );
    // Every member at once, and less often than the sum of its parts one by one.
    let whole = memory(Returned::AnnData);
    assert!(whole > layer + CELL_TABLE + N_CELLS * 50 * 4 + RUN);
    assert!(whole < 3 * layer + RUN);
    // Absurd sizes saturate.
    let huge = scan_of(u64::from(u32::MAX), 1 << 20, 1 << 40);
    assert!(Returned::Dense("counts".to_owned()).memory(&huge) > 1 << 53);
}

#[test]
fn huge_sizes_saturate() {
    let plan = scan_of(u64::from(u32::MAX), 4, i64::MAX as u64)
        .scale(Some("counts"), "scaled", true, None)
        .unwrap();
    let estimate = estimate_all(&plan);
    // 2^63 entries of 8 bytes: more than `u64::MAX` bytes per pass.
    assert_eq!(estimate.bytes_read(), u64::MAX);
    // A block holds 2^63 x 4 096 / (2^32 - 1) entries: computed without overflow.
    assert!(estimate.peak_memory() > 1 << 46);
}

#[test]
fn an_absurd_doublet_ratio_saturates() {
    // `sim_doublet_ratio` 1e300: the doublet rows overflow `u128` and must saturate,
    // not wrap into a small estimate (bug-hunter, 6.12).
    let plan = scan()
        .scrublet(
            Some("counts"),
            Scrublet {
                sim_doublet_ratio: 1e300,
                ..Scrublet::default()
            },
        )
        .unwrap();
    assert_eq!(estimate_all(&plan).peak_memory(), u64::MAX);
}

#[test]
fn assumed_chunk_sizes_are_the_writer_defaults() {
    assert_eq!(
        ASSUMED_NNZ_CHUNK_SIZE,
        cytoplex_store::DEFAULT_NNZ_CHUNK_SIZE
    );
    assert_eq!(
        ASSUMED_NNZ_SHARD_SIZE,
        cytoplex_store::DEFAULT_NNZ_SHARD_SIZE
    );
}

#[test]
fn steps_read_the_tables_they_need() {
    let scan_only = estimate_all(&scan());
    let resident = |plan: &Arc<Plan>| estimate_all(plan).resident_memory() - 56;
    // A cell filter reads the cell table; a feature filter the feature table.
    let cells = scan()
        .filter_cells(
            &cytoplex_core::Expr::binary(
                CellExpr::column("score"),
                cytoplex_core::BinaryOp::Gt,
                cytoplex_core::Literal::Int(0),
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(resident(&cells), CELL_TABLE);
    let features = scan()
        .filter_features(
            &FeatureExpr::column("feature_id")
                .str(cytoplex_core::StrFunction::StartsWith("MT-".to_owned()))
                .unwrap(),
        )
        .unwrap();
    assert_eq!(resident(&features), FEATURE_TABLE);
    // `with_cells` reading one feature's values reads both; `take_cells` the cell table,
    // `select_features` the feature table; a sink both.
    let feature_values = scan()
        .with_cells([(
            "g1".to_owned(),
            CellExpr::feature_values(Some("counts".to_owned()), "G1"),
        )])
        .unwrap();
    assert_eq!(
        resident(&feature_values),
        N_CELLS * 4 + CELL_TABLE + FEATURE_TABLE
    );
    let taken = scan().take_cells(["c1".to_owned()]).unwrap();
    assert_eq!(resident(&taken), CELL_TABLE);
    let selected = scan().select_features(["G1".to_owned()]).unwrap();
    assert_eq!(resident(&selected), FEATURE_TABLE);
    let sink = scan()
        .sink(Sink::Zarr {
            path: "out.cpx".to_owned(),
        })
        .unwrap();
    assert_eq!(resident(&sink), CELL_TABLE + FEATURE_TABLE);
    // A map reads no table.
    let log1p = scan().log1p(Some("counts"), "log1p").unwrap();
    assert_eq!(resident(&log1p), scan_only.resident_memory() - 56);
}

#[test]
fn an_enum_column_holds_its_categories() {
    let json = schema_json(N_CELLS, N_FEATURES, 2_000_000).replace(
        r#"{"name": "feature_id", "dtype": "String"}"#,
        r#"{"name": "feature_id", "dtype": "String"},
    {"name": "symbol", "dtype": "Enum", "n_categories": 30000, "ordered": false}"#,
    );
    let schema: AtlasSchema = serde_json::from_str(&json).unwrap();
    let features: Vec<String> = (0..N_FEATURES)
        .map(|feature| format!("G{feature}"))
        .collect();
    let plan = Plan::scan("estimate.cpx", schema, FeatureIds::new(features))
        .filter_features(
            &FeatureExpr::column("symbol")
                .str(cytoplex_core::StrFunction::StartsWith("MT-".to_owned()))
                .unwrap(),
        )
        .unwrap();
    let estimate = estimate_all(&plan);
    // A 4-byte code per feature and 160 bytes per category, used or not.
    let symbol = N_FEATURES * 4 + 30_000 * 160;
    assert_eq!(estimate.resident_memory() - 56, FEATURE_TABLE + symbol);
    // A second Enum column: reading takes half again both, decoding at once.
    let json = json.replace(
        r#""ordered": false}"#,
        r#""ordered": false},
    {"name": "name", "dtype": "Enum", "n_categories": 30000, "ordered": false}"#,
    );
    let schema: AtlasSchema = serde_json::from_str(&json).unwrap();
    let features: Vec<String> = (0..N_FEATURES)
        .map(|feature| format!("G{feature}"))
        .collect();
    let two = Plan::scan("estimate.cpx", schema, FeatureIds::new(features))
        .filter_features(
            &FeatureExpr::column("symbol")
                .str(cytoplex_core::StrFunction::StartsWith("MT-".to_owned()))
                .unwrap(),
        )
        .unwrap();
    // Reading only the feature column: no layer streams, the table read is the blocks
    // term.
    let output = Output::members(&two, [Member::FeatureColumn("symbol".into())]).unwrap();
    let reading = physical_plan(&[output], OptimizeOptions::ALL, store_read_each_pass())
        .estimate()
        .block_memory();
    assert_eq!(reading, 2 * symbol * 3 / 2);
    assert_eq!((ASSUMED_STRING_BYTES, ASSUMED_CATEGORY_BYTES), (40, 160));
}

#[test]
fn a_filter_copies_the_blocks_it_rewrites() {
    let predicate = cytoplex_core::Expr::binary(
        CellExpr::column("score"),
        cytoplex_core::BinaryOp::Gt,
        cytoplex_core::Literal::Int(0),
    )
    .unwrap();
    // Before `log1p`: the filter copies each block of `counts` (its mean entries and
    // `indptr`) into a buffer from the pool and gives the joined one back; with the
    // `log1p` block that is more than reading the tiles.
    let plan = scan()
        .filter_cells(&predicate)
        .unwrap()
        .log1p(Some("counts"), "log1p")
        .unwrap();
    let copy = 819_200 * 8 + 4_097 * 8;
    let per_block = HELD_BLOCK + 2 * copy;
    assert!(per_block > SCAN_BLOCK);
    // The first window's two blocks at once: more than the last block's work with the
    // consumer's block of both layers. A block holds at most 2 buffers at once (the
    // joined block and its copy, then the copy and `log1p`, which takes the joined
    // block's buffers back, task 5.16): the first window allocated 4, the consumer
    // holds 2 and the last block takes the other 2 back, its read too (task 5.18).
    assert!(2 * per_block > per_block + 2 * HELD_BLOCK);
    assert_eq!(estimate_all(&plan).block_memory(), 2 * per_block);
    // A second filter copies into the buffers the first gave back: no more memory.
    let feature_filter = FeatureExpr::column("feature_id")
        .str(cytoplex_core::StrFunction::StartsWith("MT-".to_owned()))
        .unwrap();
    let twice = scan()
        .filter_cells(&predicate)
        .unwrap()
        .filter_features(&feature_filter)
        .unwrap()
        .log1p(Some("counts"), "log1p")
        .unwrap();
    assert_eq!(
        estimate_all(&twice).block_memory(),
        estimate_all(&plan).block_memory()
    );
    // After `log1p` a filter copies both layers: a block holds 4 buffers at once, the
    // first window allocated 8. While the last block is read (task 5.18: it takes 1
    // back, at its own 1 808 rows, task 5.21), the consumer holds 2 and the pool keeps
    // 5, more than while it computes.
    let after = plan.filter_features(&feature_filter).unwrap();
    assert!(LAST_READ + 5 * HELD_BLOCK > (per_block + copy) + 2 * HELD_BLOCK);
    assert_eq!(
        estimate_all(&after).block_memory(),
        LAST_READ + 2 * HELD_BLOCK + 5 * HELD_BLOCK + spare(8, HELD_BLOCK)
    );
}

/// The estimate counts the spare room the store's buffers take (issue #69).
#[test]
fn a_reused_buffers_spare_room_is_the_stores() {
    assert_eq!(
        cytoplex_plan::REUSED_BUFFER_SPARE_DIVISOR,
        cytoplex_store::REUSED_BUFFER_SPARE_DIVISOR as u64
    );
}
