//! The tile reader reads exactly the tiles a selection touches (format.md §4.7), joins
//! them into CellBlocks over the selected features (§4.8), gives the same stream on any
//! thread count (R11), checks `format_version` on open (§3, §11) and rejects bad
//! selections with coded errors (R10).
//!
//! Reads are counted by [`CountingStore`], a storage wrapper passed to the reader (no
//! global state, R7), and mapped back to inner chunks through each shard's index.
//!
//! Every test runs on each backend of `backends.rs` (task 2.8): the local
//! filesystem, HTTP, and S3 (MinIO) when configured. The reads counted are the same on
//! all of them, since remote storage reads the byte ranges zarrs asks for.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::backends::{Backend, Storage, backends, storage};
use cytoplex_store::{
    AxisSelection, BlockBuffers, CellBlockParts, CellData, CellValues, CsrMatrix, FORMAT_VERSION,
    LayerReader, LayerValue, LayerWriteOptions, SelectedBlock, TileGrid, Tiling, ValueDtype,
    read_layer, write_layer,
};
use proptest::prelude::*;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::{MaybeBytesIterator, ReadableStorageTraits, StorageError, StoreKey};

/// A readable store that records every byte range read, per key.
struct CountingStore<S> {
    inner: S,
    reads: Mutex<Vec<(String, ByteRange)>>,
}

impl<S> CountingStore<S> {
    fn new(inner: S) -> Self {
        Self {
            inner,
            reads: Mutex::new(Vec::new()),
        }
    }

    /// The reads so far, emptying the record.
    fn take(&self) -> Vec<(String, ByteRange)> {
        std::mem::take(&mut *self.reads.lock().unwrap())
    }
}

impl<S: ReadableStorageTraits> ReadableStorageTraits for CountingStore<S> {
    // `get` and `get_partial` default to `get_partial_many`, so every read passes here.
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let mut reads = self.reads.lock().unwrap();
        reads.extend(ranges.iter().map(|range| (key.as_str().to_owned(), *range)));
        drop(reads);
        self.inner
            .get_partial_many(key, Box::new(ranges.into_iter()))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.inner.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.inner.supports_get_partial()
    }
}

const LAYER: &str = "x";

fn root_json(version: &str) -> String {
    format!(
        r#"{{"zarr_format":3,"node_type":"group","attributes":{{"cytoplex":{{"format_version":"{version}"}}}}}}"#
    )
}

/// Write `matrix` as layer `x` of a new store with a root `zarr.json` of this cytoplex's
/// `FORMAT_VERSION`.
fn write_store<T: LayerValue>(
    dir: &Path,
    matrix: &CsrMatrix<T>,
    tiling: Tiling,
    options: &LayerWriteOptions,
) {
    write_layer(dir, LAYER, matrix, tiling, options).unwrap();
    std::fs::write(dir.join("zarr.json"), root_json(FORMAT_VERSION)).unwrap();
}

/// A dense `n_cells x n_features` matrix with value `1 + i * n_features + j` (no zeros), so
/// every tile is non-empty.
fn dense(n_cells: u64, n_features: u64) -> CsrMatrix<f32> {
    let mut matrix = CsrMatrix {
        n_cells,
        n_features,
        indptr: vec![0],
        indices: Vec::new(),
        data: Vec::new(),
    };
    for cell in 0..n_cells {
        for feature in 0..n_features {
            matrix.indices.push(feature as u32);
            matrix.data.push((1 + cell * n_features + feature) as f32);
        }
        matrix.indptr.push(matrix.indices.len() as u64);
    }
    matrix
}

/// Block buffers for [`cytoplex_store::CellBlocks::with_buffers`] (task 5.18) that come
/// dirty: values left in them, the data of the other dtype, so the reader must clear
/// them. Counts the takes.
#[derive(Default)]
struct DirtyBuffers {
    taken: AtomicUsize,
}

impl BlockBuffers for DirtyBuffers {
    fn take(&self, _dtype: ValueDtype, _entries: usize) -> CellBlockParts {
        self.taken.fetch_add(1, Ordering::Relaxed);
        let mut parts = CellBlockParts::new(ValueDtype::U32);
        parts.indptr.extend_from_slice(&[7; 33]);
        parts.indices.extend_from_slice(&[9; 100]);
        if let CellData::U32(values) = &mut parts.data {
            values.extend_from_slice(&[5; 100]);
        }
        parts
    }
}

fn open<S: ?Sized + ReadableStorageTraits + 'static>(
    storage: Arc<S>,
    n_cells: u64,
    n_features: u64,
    tiling: Tiling,
) -> LayerReader<S> {
    let grid = TileGrid::new(n_cells, n_features, tiling).unwrap();
    LayerReader::open(storage, "test.cpx", LAYER, grid).unwrap()
}

fn collect<S: ?Sized + ReadableStorageTraits + 'static>(
    reader: &LayerReader<S>,
    cells: &AxisSelection,
    features: &AxisSelection,
    blocks_in_flight: usize,
) -> Vec<SelectedBlock> {
    reader
        .cell_blocks(
            cells,
            features,
            NonZeroUsize::new(blocks_in_flight).unwrap(),
        )
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

/// The reference: rows `cells` and columns `features` of `matrix`, as (cells, CSR with
/// selection positions).
fn reference<T: Copy>(
    matrix: &CsrMatrix<T>,
    cells: &[u64],
    features: &[u64],
) -> (Vec<u64>, Vec<u64>, Vec<u32>, Vec<T>) {
    let mut indptr = vec![0];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for &cell in cells {
        let row = matrix.indptr[cell as usize] as usize..matrix.indptr[cell as usize + 1] as usize;
        for at in row {
            let feature = u64::from(matrix.indices[at]);
            if let Ok(position) = features.binary_search(&feature) {
                indices.push(position as u32);
                data.push(matrix.data[at]);
            }
        }
        indptr.push(indices.len() as u64);
    }
    (cells.to_vec(), indptr, indices, data)
}

/// Join a stream into one (cells, indptr, indices, data), checking each block's shape.
fn join(blocks: &[SelectedBlock], n_features: u64) -> (Vec<u64>, Vec<u64>, Vec<u32>, Vec<f32>) {
    let mut cells = Vec::new();
    let mut indptr = vec![0];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    let mut last_block = None;
    for SelectedBlock {
        cell_block,
        cells: block_cells,
        block,
    } in blocks
    {
        // Blocks split from one cell block (task 5.5) share its number.
        assert!(last_block <= Some(*cell_block), "blocks out of cell order");
        last_block = Some(*cell_block);
        assert_eq!(block.n_features(), n_features);
        assert_eq!(block.n_rows(), block_cells.len());
        assert!(!block_cells.is_empty(), "a block without selected cells");
        assert_eq!(block.indptr()[0], 0);
        let offset = indices.len() as u64;
        indptr.extend(block.indptr()[1..].iter().map(|end| offset + end));
        indices.extend_from_slice(block.indices());
        match block.data() {
            CellValues::F32(values) => data.extend_from_slice(values),
            CellValues::U32(values) => data.extend(values.iter().map(|&value| value as f32)),
        }
        cells.extend_from_slice(block_cells);
    }
    (cells, indptr, indices, data)
}

/// Which part of a sharded array's shard a byte range read: its index, one inner chunk,
/// or nothing because the shard is not stored (all fill values, format.md §4.4). A
/// whole-shard read is a read of each inner chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ShardPart {
    Index,
    Inner(usize),
    Missing,
    /// Not stored in the shard (all fill values), seen in a shard index read.
    Absent(usize),
}

/// Map a read of shard file `path` to the part it reads, using the shard index at the
/// end (`[offset, nbytes]` u64 pairs, then a crc32c, format.md §4.4).
fn shard_part(path: &Path, range: ByteRange, n_inner: usize) -> Vec<ShardPart> {
    let Ok(metadata) = std::fs::metadata(path) else {
        return vec![ShardPart::Missing];
    };
    let size = metadata.len();
    let (offset, length) = match range {
        ByteRange::FromStart(offset, Some(length)) => (offset, length),
        ByteRange::FromStart(offset, None) => (offset, size - offset),
        ByteRange::Suffix(length) => (size - length, length),
    };
    if (offset, length) == (0, size) {
        return (0..n_inner).map(ShardPart::Inner).collect();
    }
    let index_len = n_inner as u64 * 16 + 4;
    let bytes = std::fs::read(path).unwrap();
    let index = &bytes[(size - index_len) as usize..];
    let word = |at: usize| u64::from_le_bytes(index[at * 8..at * 8 + 8].try_into().unwrap());
    if (offset, length) == (size - index_len, index_len) {
        let absent = (0..n_inner).filter(|&inner| word(2 * inner) == u64::MAX);
        return std::iter::once(ShardPart::Index)
            .chain(absent.map(ShardPart::Absent))
            .collect();
    }
    (0..n_inner)
        .find(|&inner| (word(2 * inner), word(2 * inner + 1)) == (offset, length))
        .map(|inner| vec![ShardPart::Inner(inner)])
        .unwrap_or_else(|| panic!("read {range:?} of {path:?} is no index or inner chunk"))
}

/// Reads per array, mapped to (shard key, part) with their counts.
type Parts = BTreeMap<String, BTreeMap<(String, ShardPart), usize>>;

fn classify(
    dir: &Path,
    reads: &[(String, ByteRange)],
    n_feature_blocks: usize,
    inner_per_shard: usize,
) -> Parts {
    let mut parts = Parts::new();
    for (key, range) in reads {
        let rest = key
            .strip_prefix(&format!("layers/{LAYER}/"))
            .unwrap_or_else(|| panic!("read outside the layer: {key}"));
        let (array, shard) = rest
            .split_once("/c/")
            .unwrap_or_else(|| panic!("not a chunk read: {key}"));
        let n_inner = match array {
            "indptr" => n_feature_blocks,
            "indices" | "data" => inner_per_shard,
            other => panic!("array {other} read while streaming"),
        };
        let found = shard_part(&dir.join(key), *range, n_inner);
        let array_parts = parts.entry(array.to_owned()).or_default();
        for part in found {
            *array_parts.entry((shard.to_owned(), part)).or_default() += 1;
        }
    }
    parts
}

/// The inner chunks of `K` entries, as `(shard, inner)` with `S / K` per shard, that
/// overlap the entry ranges `[start, end)`.
fn entry_chunks(
    ranges: &[(u64, u64)],
    k: u64,
    inner_per_shard: u64,
) -> BTreeSet<(String, ShardPart)> {
    let mut chunks = BTreeSet::new();
    for &(start, end) in ranges {
        for chunk in start / k..=(end - 1) / k {
            let shard = (chunk / inner_per_shard).to_string();
            chunks.insert((shard, ShardPart::Inner((chunk % inner_per_shard) as usize)));
        }
    }
    chunks
}

// 10 cells in cell blocks of 4 (last block 2 rows), 10 features in feature blocks of 3
// (last block 1 feature). Inner chunks of 2 entries, 2 inner chunks per shard.
const N_CELLS: u64 = 10;
const N_FEATURES: u64 = 10;
const TILING: Tiling = Tiling {
    cell_block_size: 4,
    feature_block_size: 3,
};
const OPTIONS: LayerWriteOptions = LayerWriteOptions {
    nnz_chunk_size: 2,
    nnz_shard_size: 4,
    zstd_level: 3,
};

/// Entry range `[start, end)` of tile `(b, g)` of the dense matrix.
fn dense_tile_range(block: u64, feature_block: u64) -> (u64, u64) {
    let grid = TileGrid::new(N_CELLS, N_FEATURES, TILING).unwrap();
    let mut start = 0;
    for b in 0..grid.n_cell_blocks() {
        for g in 0..grid.n_feature_blocks() {
            let nnz = grid.rows(b) * grid.width(g);
            if (b, g) == (block, feature_block) {
                return (start, start + nnz);
            }
            start += nnz;
        }
    }
    unreachable!()
}

/// Any backend's storage, with its reads counted.
type Counted = CountingStore<Arc<Storage>>;

fn counted_store(backend: Backend) -> (tempfile::TempDir, Arc<Counted>, LayerReader<Counted>) {
    let dir = tempfile::tempdir().unwrap();
    write_store(dir.path(), &dense(N_CELLS, N_FEATURES), TILING, &OPTIONS);
    let storage = Arc::new(CountingStore::new(storage(backend, dir.path())));
    let reader = open(storage.clone(), N_CELLS, N_FEATURES, TILING);
    let opened = storage.take();
    assert!(
        opened.iter().any(|(key, _)| key == "zarr.json"),
        "open reads the root zarr.json (format_version)"
    );
    (dir, storage, reader)
}

/// Check that streaming read exactly the tiles `cell_blocks x feature_blocks` of the
/// dense store: each inner chunk of their `indptr` once, with one shard index lookup
/// per run of adjacent feature blocks read together (task 12.10; none when a run is the
/// whole shard, read in one piece), and for `indices` and `data` exactly the inner
/// chunks overlapping those tiles' entries, with shard index lookups only on shards
/// read for entries.
fn assert_read_tiles(parts: &Parts, cell_blocks: &[u64], feature_blocks: &[u64]) {
    let n_feature_blocks = TileGrid::new(N_CELLS, N_FEATURES, TILING)
        .unwrap()
        .n_feature_blocks();
    let mut indptr = BTreeMap::new();
    let mut ranges = Vec::new();
    for &b in cell_blocks {
        let shard = format!("{b}/0/0");
        let runs = feature_blocks
            .iter()
            .enumerate()
            .filter(|&(at, &g)| at == 0 || feature_blocks[at - 1] + 1 != g)
            .count();
        if !feature_blocks.is_empty() && feature_blocks.len() as u64 != n_feature_blocks {
            *indptr.entry((shard.clone(), ShardPart::Index)).or_default() += runs;
        }
        for &g in feature_blocks {
            *indptr
                .entry((shard.clone(), ShardPart::Inner(g as usize)))
                .or_default() += 1;
            ranges.push(dense_tile_range(b, g));
        }
    }
    let mut indptr_read = parts.get("indptr").cloned().unwrap_or_default();
    indptr_read.retain(|(_, part), _| !matches!(part, ShardPart::Absent(_)));
    assert_eq!(indptr_read, indptr, "indptr reads: {parts:#?}");
    let expected = if ranges.is_empty() {
        BTreeSet::new()
    } else {
        entry_chunks(&ranges, 2, 2)
    };
    for array in ["indices", "data"] {
        let found = parts.get(array).cloned().unwrap_or_default();
        let missing: BTreeSet<&String> = found
            .keys()
            .filter(|(_, part)| *part == ShardPart::Missing)
            .map(|(shard, _)| shard)
            .collect();
        // Inner chunks read, plus expected ones that need no read: not stored in their
        // shard (seen in its index) or in a shard that is not stored (all fill values).
        let inner: BTreeSet<_> = found
            .keys()
            .filter_map(|(shard, part)| match part {
                ShardPart::Inner(inner) => Some((shard.clone(), ShardPart::Inner(*inner))),
                ShardPart::Absent(inner) => Some((shard.clone(), ShardPart::Inner(*inner)))
                    .filter(|chunk| expected.contains(chunk)),
                _ => None,
            })
            .chain(
                expected
                    .iter()
                    .filter(|(shard, _)| missing.contains(shard))
                    .cloned(),
            )
            .collect();
        assert_eq!(inner, expected, "{array} inner chunks read");
        for (shard, part) in found.keys() {
            if !matches!(part, ShardPart::Inner(_)) {
                assert!(
                    expected.iter().any(|(read, _)| read == shard),
                    "{array}: shard {shard} read but holds no selected tile"
                );
            }
        }
    }
    let arrays: Vec<&String> = parts.keys().collect();
    assert!(
        arrays
            .iter()
            .all(|array| ["indptr", "indices", "data"].contains(&array.as_str()))
    );
}

#[test]
fn three_features_read_one_feature_block_per_cell_block() {
    for backend in backends() {
        let (dir, storage, reader) = counted_store(backend);
        // Features 3, 4 and 5 are feature block 1.
        let features = AxisSelection::Indices(vec![3, 4, 5]);
        let blocks = collect(&reader, &AxisSelection::All, &features, 2);
        assert_eq!(blocks.len(), 3);
        let parts = classify(dir.path(), &storage.take(), 4, 2);
        // Per cell block exactly one indptr shard index lookup and inner chunk (b, 1), and
        // only the entry chunks of tiles (b, 1).
        assert_read_tiles(&parts, &[0, 1, 2], &[1]);
        let full = dense(N_CELLS, N_FEATURES);
        let all_cells: Vec<u64> = (0..N_CELLS).collect();
        let expected = reference(&full, &all_cells, &[3, 4, 5]);
        assert_eq!(join(&blocks, 3), expected);
    }
}

#[test]
fn cell_selection_skips_cell_blocks_and_features_in_two_blocks_read_two() {
    for backend in backends() {
        let (dir, storage, reader) = counted_store(backend);
        // Cells 1 and 9: blocks 0 and 2, block 1 is skipped. Features 2 and 9: blocks 0 and
        // 3.
        let cells = AxisSelection::Indices(vec![1, 9]);
        let features = AxisSelection::Indices(vec![2, 9]);
        let blocks = collect(&reader, &cells, &features, 1);
        assert_eq!(
            blocks
                .iter()
                .map(|block| block.cell_block)
                .collect::<Vec<_>>(),
            vec![0, 2]
        );
        let parts = classify(dir.path(), &storage.take(), 4, 2);
        assert_read_tiles(&parts, &[0, 2], &[0, 3]);
        let expected = reference(&dense(N_CELLS, N_FEATURES), &[1, 9], &[2, 9]);
        assert_eq!(join(&blocks, 2), expected);
        // Feature 9 is position 1 of the selection.
        assert_eq!(blocks[1].block.indices(), &[0, 1]);
    }
}

#[test]
fn every_tile_is_read_once_for_a_full_read() {
    // Each cell block's tiles in one read per array (task 12.10): every inner chunk
    // decoded once, also those a tile boundary crosses.
    for backend in backends() {
        let (dir, storage, reader) = counted_store(backend);
        let blocks = collect(&reader, &AxisSelection::All, &AxisSelection::All, 3);
        let parts = classify(dir.path(), &storage.take(), 4, 2);
        assert_read_tiles(&parts, &[0, 1, 2], &[0, 1, 2, 3]);
        let full = dense(N_CELLS, N_FEATURES);
        let (cells, indptr, indices, data) = join(&blocks, N_FEATURES);
        assert_eq!(cells, (0..N_CELLS).collect::<Vec<_>>());
        assert_eq!(
            (indptr, indices, data),
            (full.indptr, full.indices, full.data)
        );
    }
}

#[test]
fn empty_selections_read_no_tiles() {
    for backend in backends() {
        let (_dir, storage, reader) = counted_store(backend);
        let none = AxisSelection::Indices(Vec::new());
        assert!(collect(&reader, &none, &AxisSelection::All, 2).is_empty());
        assert!(collect(&reader, &AxisSelection::Range(3..3), &AxisSelection::All, 2).is_empty());
        // No features: one block per selected cell block, rows without entries.
        let blocks = collect(&reader, &AxisSelection::Range(2..6), &none, 2);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].cells, vec![2, 3]);
        assert_eq!(blocks[1].cells, vec![4, 5]);
        assert_eq!(blocks[0].block.indptr(), &[0, 0, 0]);
        assert_eq!(blocks[0].block.n_features(), 0);
        assert!(blocks[1].block.data().is_empty());
        assert!(storage.take().is_empty(), "an empty selection read storage");
    }
}

#[test]
fn stream_is_identical_on_any_thread_count() {
    let dir = tempfile::tempdir().unwrap();
    let matrix = random_matrix(37, 23, 0.3, 7);
    let tiling = Tiling {
        cell_block_size: 5,
        feature_block_size: 4,
    };
    write_store(dir.path(), &matrix, tiling, &OPTIONS);
    for backend in backends() {
        let reader = open(storage(backend, dir.path()), 37, 23, tiling);
        let cells = AxisSelection::Indices((0..37).filter(|cell| cell % 3 != 1).collect());
        let features = AxisSelection::Indices(vec![0, 3, 4, 5, 9, 16, 22]);
        let run = |threads: usize, in_flight: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| collect(&reader, &cells, &features, in_flight))
        };
        let single = run(1, 1);
        assert_eq!(single.len(), 8);
        for (threads, in_flight) in [(1, 4), (4, 1), (4, 3), (8, 8), (3, 100)] {
            assert_eq!(
                run(threads, in_flight),
                single,
                "{backend:?}: {threads} threads, {in_flight} in flight"
            );
        }
    }
}

#[test]
fn zero_cell_and_zero_feature_stores() {
    for (n_cells, n_features) in [(0, 5), (6, 0), (0, 0)] {
        let dir = tempfile::tempdir().unwrap();
        write_store(dir.path(), &dense(n_cells, n_features), TILING, &OPTIONS);
        for backend in backends() {
            let reader = open(storage(backend, dir.path()), n_cells, n_features, TILING);
            let blocks = collect(&reader, &AxisSelection::All, &AxisSelection::All, 2);
            assert_eq!(
                blocks.len() as u64,
                n_cells.div_ceil(4),
                "{backend:?}: {n_cells} x {n_features}"
            );
            for block in &blocks {
                assert_eq!(block.block.nnz(), 0);
                assert_eq!(block.block.n_features(), 0);
            }
        }
    }
}

#[test]
fn uint32_layers_stream_uint32_values() {
    let dir = tempfile::tempdir().unwrap();
    let matrix = CsrMatrix::<u32> {
        n_cells: 3,
        n_features: 4,
        indptr: vec![0, 2, 2, 3],
        indices: vec![0, 3, 2],
        data: vec![5, 6, 7],
    };
    write_store(dir.path(), &matrix, TILING, &OPTIONS);
    for backend in backends() {
        let reader = open(storage(backend, dir.path()), 3, 4, TILING);
        let blocks = collect(&reader, &AxisSelection::All, &AxisSelection::Range(2..4), 1);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].block.indptr(), &[0, 1, 1, 2]);
        assert_eq!(blocks[0].block.indices(), &[1, 0]);
        assert_eq!(blocks[0].block.data(), CellValues::U32(&[6, 7]));
    }
}

fn error_of<T>(result: Result<T, cytoplex_error::CytoplexError>) -> cytoplex_error::CytoplexError {
    match result {
        Ok(_) => panic!("expected an error"),
        Err(error) => error,
    }
}

#[test]
fn bad_selections_fail_before_reading() {
    for backend in backends() {
        let (_dir, storage, reader) = counted_store(backend);
        let one = NonZeroUsize::new(1).unwrap();
        let cases = [
            (
                AxisSelection::All,
                AxisSelection::Indices(vec![2, 10]),
                "invalid features selection: position 1 is 10, not below the axis length 10",
            ),
            (
                AxisSelection::All,
                AxisSelection::Indices(vec![5, 3]),
                "position 1 is 3, which does not follow 5",
            ),
            (
                AxisSelection::All,
                AxisSelection::Indices(vec![4, 4]),
                "position 1 repeats 4",
            ),
            (
                AxisSelection::Range(0..11),
                AxisSelection::All,
                "invalid cells selection: range 0..11 ends after the axis length 10",
            ),
            (
                AxisSelection::Indices(vec![9, 0]),
                AxisSelection::All,
                "invalid cells selection: position 1 is 0, which does not follow 9",
            ),
        ];
        for (cells, features, message) in cases {
            let error = error_of(reader.cell_blocks(&cells, &features, one));
            assert_eq!(error.code(), "CP-E114");
            assert!(error.to_string().contains(message), "{error}");
            assert!(error.hint().contains("sorted, unique"), "{}", error.hint());
        }
        assert!(storage.take().is_empty());
    }
}

#[test]
fn open_checks_format_version_and_layer() {
    for backend in backends() {
        let dir = tempfile::tempdir().unwrap();
        write_layer(dir.path(), LAYER, &dense(3, 3), TILING, &OPTIONS).unwrap();
        let grid = TileGrid::new(3, 3, TILING).unwrap();
        let try_open = |layer: &str| {
            LayerReader::open(storage(backend, dir.path()), "test.cpx", layer, grid).map(|_| ())
        };
        let error = error_of(try_open(LAYER));
        assert_eq!(error.code(), "CP-E116");
        assert!(
            error
                .to_string()
                .contains("'test.cpx' is not a cytoplex store: no root zarr.json")
        );
        let root = dir.path().join("zarr.json");
        std::fs::write(
            &root,
            r#"{"zarr_format":3,"node_type":"group","attributes":{}}"#,
        )
        .unwrap();
        assert!(
            error_of(try_open(LAYER))
                .to_string()
                .contains("no string attributes.cytoplex.format_version")
        );
        std::fs::write(&root, "not json").unwrap();
        assert!(
            error_of(try_open(LAYER))
                .to_string()
                .contains("not valid JSON")
        );
        for version in ["0.5", "1.0", "0.10", ""] {
            std::fs::write(&root, root_json(version)).unwrap();
            let error = error_of(try_open(LAYER));
            assert_eq!(error.code(), "CP-E115", "{version}");
            assert!(
                error.to_string().contains(&format!(
                    "has format_version '{version}', but this cytoplex reads only '0.1', '0.2', '0.3', '0.4'"
                )),
                "{error}"
            );
        }
        // A 0.1 store stores uint32 indices (format.md §4.2): this layer's uint16 ones
        // are refused under a 0.1 root.
        std::fs::write(&root, root_json("0.1")).unwrap();
        let error = error_of(try_open(LAYER));
        assert_eq!(error.code(), "CP-E107");
        assert!(
            error
                .to_string()
                .contains("array indices has dtype uint16, not uint32 (format_version 0.1"),
            "{error}"
        );
        for version in ["0.2", "0.3", "0.4"] {
            std::fs::write(&root, root_json(version)).unwrap();
            try_open(LAYER).unwrap();
        }
        assert_eq!(error_of(try_open("y")).code(), "CP-E109");
        assert_eq!(error_of(try_open("a/b")).code(), "CP-E102");
    }
}

#[test]
fn corrupt_tile_is_reported_and_ends_the_stream() {
    let dir = tempfile::tempdir().unwrap();
    write_store(dir.path(), &dense(N_CELLS, N_FEATURES), TILING, &OPTIONS);
    // Replace tile (1, 0)'s indptr inner chunk with that of tile (1, 3) (narrower, fewer
    // entries) by swapping shards: cell block 1's indptr shard becomes block 2's.
    let indptr = dir.path().join(format!("layers/{LAYER}/indptr/c"));
    std::fs::copy(indptr.join("2/0/0"), indptr.join("1/0/0")).unwrap();
    for backend in backends() {
        let reader = open(storage(backend, dir.path()), N_CELLS, N_FEATURES, TILING);
        let stream: Vec<_> = reader
            .cell_blocks(
                &AxisSelection::All,
                &AxisSelection::Indices(vec![0]),
                NonZeroUsize::new(3).unwrap(),
            )
            .unwrap()
            .collect();
        assert_eq!(stream.len(), 2, "the stream ends after the error");
        assert!(stream[0].is_ok());
        let error = stream[1].as_ref().unwrap_err();
        assert_eq!(error.code(), "CP-E107");
        assert!(
            error.to_string().contains("tile (1, 0)"),
            "{backend:?}: {error}"
        );
        // Blocks of one row (task 5.5) still check the whole tile's indptr.
        let rows = TILING.cell_block_size as usize;
        let stream: Vec<_> = reader
            .cell_blocks_of_rows(
                &AxisSelection::All,
                &AxisSelection::Indices(vec![0]),
                NonZeroU64::MIN,
                NonZeroUsize::new(3).unwrap(),
            )
            .unwrap()
            .collect();
        assert_eq!(
            stream.len(),
            rows + 1,
            "{backend:?}: one row per block until the error"
        );
        let error = stream[rows].as_ref().unwrap_err();
        assert_eq!(error.code(), "CP-E107");
        assert!(error.to_string().contains("tile (1, 0)"), "{error}");
    }
}

/// Issue #68: a missing shard of `data` reads as zeros, which a layer never stores. Every
/// read that touches it is refused and names it; the others still give their values.
#[test]
fn a_missing_data_shard_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let matrix = dense(N_CELLS, N_FEATURES);
    write_store(dir.path(), &matrix, TILING, &OPTIONS);
    let shards = dir.path().join(format!("layers/{LAYER}/data/c"));
    let n_shards = std::fs::read_dir(&shards).unwrap().count();
    assert!(n_shards > 2, "{n_shards}");
    let held = dir.path().join("held");
    for shard in 0..n_shards {
        let key = format!("layers/{LAYER}/data/c/{shard}");
        std::fs::rename(dir.path().join(&key), &held).unwrap();
        let whole = read_layer::<f32>(dir.path(), LAYER, N_CELLS, N_FEATURES, TILING).unwrap_err();
        assert_eq!(whole.code(), "CP-E107");
        assert!(whole.to_string().contains(&format!("'{key}'")), "{whole}");
        for backend in backends() {
            let reader = open(storage(backend, dir.path()), N_CELLS, N_FEATURES, TILING);
            for rows in [1, TILING.cell_block_size] {
                let mut refused = 0;
                for cell in 0..N_CELLS {
                    let block = reader
                        .cell_blocks_of_rows(
                            &AxisSelection::Indices(vec![cell]),
                            &AxisSelection::All,
                            NonZeroU64::new(rows).unwrap(),
                            NonZeroUsize::MIN,
                        )
                        .unwrap()
                        .next()
                        .unwrap();
                    match block {
                        Ok(block) => {
                            let CellValues::F32(values) = block.block.data() else {
                                panic!("float32 layer");
                            };
                            let row = (cell * N_FEATURES) as usize;
                            assert_eq!(values, &matrix.data[row..row + N_FEATURES as usize]);
                        }
                        Err(error) => {
                            assert_eq!(error.code(), "CP-E107");
                            assert!(error.to_string().contains(&key), "{backend:?}: {error}");
                            refused += 1;
                        }
                    }
                }
                assert!(refused > 0, "{backend:?}: shard {shard}");
            }
        }
        std::fs::rename(&held, dir.path().join(&key)).unwrap();
    }
    read_layer::<f32>(dir.path(), LAYER, N_CELLS, N_FEATURES, TILING).unwrap();
}

/// A random matrix of the given density, from its own seeded generator (memory/test_seed_isolation.md).
fn random_matrix(n_cells: u64, n_features: u64, density: f64, seed: u64) -> CsrMatrix<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut matrix = CsrMatrix {
        n_cells,
        n_features,
        indptr: vec![0],
        indices: Vec::new(),
        data: Vec::new(),
    };
    for _ in 0..n_cells {
        for feature in 0..n_features {
            if next() < density {
                matrix.indices.push(feature as u32);
                matrix.data.push((next() * 100.0) as f32 + 1.0);
            }
        }
        matrix.indptr.push(matrix.indices.len() as u64);
    }
    matrix
}

fn subset(n: u64, mask: &[bool]) -> Vec<u64> {
    (0..n)
        .filter(|&at| mask[at as usize % mask.len()])
        .collect()
}

proptest! {
    #![proptest_config(crate::property_cases::config(48))]

    /// Any canonical selection gives the rows and columns of the whole layer.
    #[test]
    fn selections_match_the_whole_layer(
        n_cells in 0_u64..30,
        n_features in 0_u64..20,
        cell_block_size in 1_u64..8,
        feature_block_size in 1_u64..7,
        density in 0.0_f64..0.8,
        seed in any::<u64>(),
        cell_mask in proptest::collection::vec(any::<bool>(), 1..9),
        feature_mask in proptest::collection::vec(any::<bool>(), 1..9),
        as_range in any::<bool>(),
        in_flight in 1_usize..5,
        max_rows in 1_u64..9,
        part_rows in 1_u64..9,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let tiling = Tiling { cell_block_size, feature_block_size };
        let matrix = random_matrix(n_cells, n_features, density, seed);
        write_store(dir.path(), &matrix, tiling, &OPTIONS);
        let whole: CsrMatrix<f32> = read_layer(dir.path(), LAYER, n_cells, n_features, tiling).unwrap();
        let cells = subset(n_cells, &cell_mask);
        let features = subset(n_features, &feature_mask);
        let (cell_selection, cell_list) = if as_range {
            let end = n_cells.min(cell_mask.len() as u64 * 3);
            let start = end / 3;
            (AxisSelection::Range(start..end), (start..end).collect())
        } else {
            (AxisSelection::Indices(cells.clone()), cells)
        };
        let expected = reference(&whole, &cell_list, &features);
        for backend in backends() {
            let reader = open(storage(backend, dir.path()), n_cells, n_features, tiling);
            let feature_selection = AxisSelection::Indices(features.clone());
            let blocks = collect(&reader, &cell_selection, &feature_selection, in_flight);
            prop_assert_eq!(join(&blocks, features.len() as u64), expected.clone(), "{:?}", backend);
            // Blocks of at most max_rows rows (task 5.5) give the same rows, in order.
            let split = reader
                .cell_blocks_of_rows(
                    &cell_selection,
                    &feature_selection,
                    NonZeroU64::new(max_rows).unwrap(),
                    NonZeroUsize::new(in_flight).unwrap(),
                )
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            prop_assert!(split.iter().all(|block| block.cells.len() as u64 <= max_rows));
            prop_assert!(split.len() >= blocks.len());
            prop_assert_eq!(join(&split, features.len() as u64), expected.clone(), "{:?}", backend);
            // Reads of max_rows rows cut into parts of part_rows in memory (task 5.14):
            // the same rows; and when the parts start where reading them would (whole
            // cell blocks read, or reads a multiple of the parts), the blocks reading
            // parts of min(max_rows, part_rows) rows gives, bit for bit.
            let parts = reader
                .cell_blocks_in_parts(
                    &cell_selection,
                    &feature_selection,
                    NonZeroU64::new(max_rows).unwrap(),
                    NonZeroU64::new(part_rows).unwrap(),
                    NonZeroUsize::new(in_flight).unwrap(),
                )
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            let read_in_parts = reader
                .cell_blocks_of_rows(
                    &cell_selection,
                    &feature_selection,
                    NonZeroU64::new(max_rows.min(part_rows)).unwrap(),
                    NonZeroUsize::new(in_flight).unwrap(),
                )
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            // Joined into buffers taken from a source (task 5.18), dirty ones too: the
            // same blocks bit for bit, every one joined into buffers it took.
            let buffers = DirtyBuffers::default();
            let pooled = reader
                .cell_blocks_in_parts(
                    &cell_selection,
                    &feature_selection,
                    NonZeroU64::new(max_rows).unwrap(),
                    NonZeroU64::new(part_rows).unwrap(),
                    NonZeroUsize::new(in_flight).unwrap(),
                )
                .unwrap()
                .with_buffers(&buffers)
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            prop_assert_eq!(buffers.taken.load(Ordering::Relaxed), parts.len());
            prop_assert_eq!(pooled.len(), parts.len());
            for (pooled, part) in pooled.iter().zip(&parts) {
                prop_assert_eq!(
                    (pooled.cell_block, &pooled.cells, &pooled.block),
                    (part.cell_block, &part.cells, &part.block)
                );
            }
            let smallest = max_rows.min(part_rows);
            prop_assert!(parts.iter().all(|block| block.cells.len() as u64 <= smallest));
            prop_assert_eq!(join(&parts, features.len() as u64), expected.clone(), "{:?}", backend);
            if max_rows % part_rows != 0 && max_rows < cell_block_size {
                continue;
            }
            prop_assert_eq!(parts.len(), read_in_parts.len());
            for (part, read) in parts.iter().zip(&read_in_parts) {
                prop_assert_eq!(
                    (part.cell_block, &part.cells, &part.block),
                    (read.cell_block, &read.cells, &read.block)
                );
            }
        }
    }
}

/// Two corrupt tiles in one cell block: the error names the first one on any thread
/// count (R11).
#[test]
fn first_corrupt_tile_is_reported_on_any_thread_count() {
    let dir = tempfile::tempdir().unwrap();
    let tiling = Tiling {
        cell_block_size: 1,
        feature_block_size: 1,
    };
    write_store(dir.path(), &dense(1, 64), tiling, &OPTIONS);
    // Tiles 5 and 40 claim 2 entries, tiles 6 and 41 none: still monotonic, ends at nnz.
    let mut offsets: Vec<u64> = (0..=64).collect();
    offsets[6] = 7;
    offsets[41] = 42;
    let local = Arc::new(FilesystemStore::new(dir.path()).unwrap());
    let array = zarrs::array::Array::open(local, &format!("/layers/{LAYER}/tile_offsets")).unwrap();
    let mut chunk = offsets.clone();
    chunk.resize(65536, 0);
    array.store_chunk_elements(&[0], &chunk).unwrap();
    for backend in backends() {
        let reader = open(storage(backend, dir.path()), 1, 64, tiling);
        for threads in [1, 2, 8, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for _ in 0..20 {
                let first = pool.install(|| {
                    reader
                        .cell_blocks(
                            &AxisSelection::All,
                            &AxisSelection::All,
                            NonZeroUsize::new(1).unwrap(),
                        )
                        .unwrap()
                        .next()
                        .unwrap()
                });
                let error = first.unwrap_err();
                assert_eq!(error.code(), "CP-E107");
                assert!(
                    error.to_string().contains("tile (0, 5)"),
                    "{backend:?}, {threads} threads: {error}"
                );
            }
        }
    }
}

/// Issue #72: `read_layer` copies each cell block straight to its place, reading small
/// blocks together. The matrix is the one written, bit for bit, on any thread count, for
/// blocks and feature blocks of any size, empty rows, tiles and blocks included, and for
/// `indices` of 16 and of 32 bits.
#[test]
fn a_whole_layer_is_the_matrix_written_on_any_thread_count() {
    let mut matrix = random_matrix(700, 90, 0.2, 72);
    // Values whose bits a conversion or a sum could change.
    for (at, value) in [f32::NAN, f32::INFINITY, f32::MIN_POSITIVE / 2.0]
        .into_iter()
        .enumerate()
    {
        matrix.data[at * 1000] = value;
    }
    // Rows 128 to 383 are empty: whole cell blocks of the smaller sizes.
    let (from, to) = (matrix.indptr[128] as usize, matrix.indptr[384] as usize);
    matrix.indices.drain(from..to);
    matrix.data.drain(from..to);
    for (row, end) in matrix.indptr.iter_mut().enumerate() {
        *end -= (*end).clamp(from as u64, to as u64) - from as u64;
        assert!(row > 0 || *end == 0);
    }
    let bits = |data: &[f32]| data.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    for (cell_block_size, feature_block_size) in [
        (1, 90),
        (7, 16),
        (128, 1),
        (300, 64),
        (1024, 65_536),
        (1024, 65_537),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let tiling = Tiling {
            cell_block_size,
            feature_block_size,
        };
        write_store(dir.path(), &matrix, tiling, &OPTIONS);
        for threads in [1, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let read = pool
                .install(|| read_layer::<f32>(dir.path(), LAYER, 700, 90, tiling))
                .unwrap();
            assert_eq!(read.indptr, matrix.indptr, "{tiling:?}, {threads} threads");
            assert_eq!(
                read.indices, matrix.indices,
                "{tiling:?}, {threads} threads"
            );
            assert_eq!(bits(&read.data), bits(&matrix.data), "{tiling:?}");
        }
    }
}
