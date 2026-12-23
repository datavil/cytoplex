//! Task 10.4's tile study tools (run by hand, not by the full check).
//!
//! Does: `convert` an input into a store with any tile shape, chunk size and zstd
//! level; `codec` re-encodes a stored layer's `indices` and `data` inner chunks in
//! candidate encodings (index width, byte shuffle, row deltas, zstd level) and times
//! their decode on one thread.
//! Does not: change the store format; the codec variants exist only in memory here.
//!
//! ```text
//! cargo run --release -p cytoplex-store --example tile_study -- convert SRC DST C G K S LEVEL [THREADS]
//! cargo run --release -p cytoplex-store --example tile_study -- codec STORE LAYER K
//! cargo run --release -p cytoplex-store --example tile_study -- lookup STORE LAYER N_FEATURES THREADS
//! ```

// A benchmark tool run by hand: bad arguments or I/O panic with a message, as tests do
// (clippy.toml allows it in tests).
#![allow(clippy::expect_used)]

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use cytoplex_store::{ConvertOptions, LayerWriteOptions, Tiling, convert};
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.first().map(String::as_str) {
        Some("convert") => convert_command(&arguments[1..]),
        Some("codec") => codec_command(&arguments[1..]),
        Some("lookup") => lookup_command(&arguments[1..]),
        _ => {
            eprintln!("usage: tile_study convert SRC DST C G K S LEVEL | codec STORE LAYER K");
            std::process::exit(2);
        }
    }
}

/// `lookup STORE LAYER N_FEATURES THREADS`: every cell's values of `N_FEATURES` features
/// spread over the table (feature 517, then every `n_features / N_FEATURES`), read through
/// the tile reader with the feature selection pushed into the read; prints the seconds of
/// the open plus the read, and the entries read.
fn lookup_command(arguments: &[String]) {
    let [store, layer, count, threads] = arguments else {
        panic!("lookup STORE LAYER N_FEATURES THREADS");
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(usize::try_from(number(threads)).expect("threads"))
        .build()
        .expect("pool");
    let count = number(count);
    let start = Instant::now();
    let schema = cytoplex_store::open_atlas_schema(Path::new(store)).expect("schema");
    let grid = cytoplex_store::TileGrid::new(schema.n_cells, schema.n_features, schema.tiling)
        .expect("grid");
    let storage = Arc::new(FilesystemStore::new(store).expect("store"));
    let reader = cytoplex_store::LayerReader::open(storage, store, layer, grid).expect("open");
    let step = (schema.n_features / count).max(1);
    let features: Vec<u64> = (0..count)
        .map(|i| 517 + i * step)
        .filter(|g| *g < schema.n_features)
        .collect();
    let in_flight = std::num::NonZeroUsize::new(usize::try_from(number(threads)).expect("threads"))
        .expect("threads");
    let entries: u64 = pool.install(|| {
        reader
            .cell_blocks(
                &cytoplex_store::AxisSelection::All,
                &cytoplex_store::AxisSelection::Indices(features),
                in_flight,
            )
            .expect("read")
            .map(|block| block.expect("block").block.nnz())
            .sum()
    });
    println!(
        "{{\"seconds\": {:.5}, \"entries\": {entries}}}",
        start.elapsed().as_secs_f64()
    );
}

fn number(text: &str) -> u64 {
    text.parse()
        .unwrap_or_else(|_| panic!("not a number: {text}"))
}

fn convert_command(arguments: &[String]) {
    let (fixed, threads) = match arguments {
        [fixed @ .., threads] if arguments.len() == 8 => (fixed, Some(number(threads))),
        _ => (arguments, None),
    };
    let [source, target, c, g, k, s, level] = fixed else {
        panic!("convert SRC DST C G K S LEVEL [THREADS]");
    };
    let options = ConvertOptions {
        overwrite: true,
        tiling: Tiling {
            cell_block_size: number(c),
            feature_block_size: number(g),
        },
        layer_options: LayerWriteOptions {
            nnz_chunk_size: number(k),
            nnz_shard_size: number(s),
            zstd_level: i32::try_from(number(level)).expect("level"),
        },
        ..ConvertOptions::default()
    };
    let pool = threads.map(|n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(usize::try_from(n).expect("threads"))
            .build()
            .expect("pool")
    });
    let start = Instant::now();
    let run = || convert(Path::new(source), Path::new(target), &options).expect("convert");
    let left_out = match &pool {
        Some(pool) => pool.install(run),
        None => run(),
    };
    assert!(left_out.is_empty());
    println!("{{\"seconds\": {:.4}}}", start.elapsed().as_secs_f64());
}

/// Whole array as little-endian `u32` words (indices, `u32` data, `f32` data bits).
fn read_words(store: &Arc<FilesystemStore>, path: &str) -> Vec<u32> {
    let array = Array::open(store.clone(), path).expect("open array");
    let subset = array.subset_all();
    match array.data_type().to_string().as_str() {
        "float32" => array
            .retrieve_array_subset_elements::<f32>(&subset)
            .expect("read")
            .into_iter()
            .map(f32::to_bits)
            .collect(),
        _ => array
            .retrieve_array_subset_elements::<u32>(&subset)
            .expect("read"),
    }
}

fn read_u64(store: &Arc<FilesystemStore>, path: &str) -> Vec<u64> {
    let array = Array::open(store.clone(), path).expect("open array");
    array
        .retrieve_array_subset_elements::<u64>(&array.subset_all())
        .expect("read")
}

/// Byte shuffle: byte `b` of element `i` goes to `b * n + i` (numcodecs' `shuffle`).
fn shuffle(bytes: &[u8], width: usize) -> Vec<u8> {
    let n = bytes.len() / width;
    let mut out = vec![0; bytes.len()];
    for i in 0..n {
        for b in 0..width {
            out[b * n + i] = bytes[i * width + b];
        }
    }
    out
}

fn unshuffle(bytes: &[u8], width: usize, out: &mut [u8]) {
    let n = bytes.len() / width;
    for b in 0..width {
        let plane = &bytes[b * n..(b + 1) * n];
        for (i, &byte) in plane.iter().enumerate() {
            out[i * width + b] = byte;
        }
    }
}

struct Variant {
    name: String,
    width: usize,
    shuffled: bool,
    chunks: Vec<Vec<u8>>,
    raw_bytes: usize,
}

fn compress(raw: &[u8], level: i32) -> Vec<u8> {
    let mut out = vec![0; zstd_safe::compress_bound(raw.len())];
    let n = zstd_safe::compress(&mut out[..], raw, level).expect("compress");
    out.truncate(n);
    out
}

fn encode(name: &str, words: &[Vec<u32>], width: usize, shuffled: bool, level: i32) -> Variant {
    let mut chunks = Vec::new();
    let mut raw_bytes = 0;
    for chunk in words {
        let raw: Vec<u8> = match width {
            2 => chunk
                .iter()
                .flat_map(|w| u16::try_from(*w).expect("fits u16").to_le_bytes())
                .collect(),
            _ => chunk.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        raw_bytes += raw.len();
        let raw = if shuffled { shuffle(&raw, width) } else { raw };
        chunks.push(compress(&raw, level));
    }
    Variant {
        name: format!("{name} L{level}"),
        width,
        shuffled,
        chunks,
        raw_bytes,
    }
}

/// Best of 5 single-thread decodes of every chunk (plus the unshuffle).
fn time_decode(variant: &Variant, chunk_entries: usize) -> f64 {
    let mut buffer = vec![0u8; chunk_entries * variant.width];
    let mut plain = vec![0u8; chunk_entries * variant.width];
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let start = Instant::now();
        for chunk in &variant.chunks {
            let n = zstd_safe::decompress(&mut buffer[..], chunk).expect("decompress");
            if variant.shuffled {
                unshuffle(&buffer[..n], variant.width, &mut plain[..n]);
            }
            std::hint::black_box(&plain);
        }
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

fn codec_command(arguments: &[String]) {
    let [store, layer, k] = arguments else {
        panic!("codec STORE LAYER K");
    };
    let chunk_entries = usize::try_from(number(k)).expect("K");
    let storage = Arc::new(FilesystemStore::new(store).expect("store"));
    let base = format!("/layers/{layer}");
    let indices = read_words(&storage, &format!("{base}/indices"));
    let data = read_words(&storage, &format!("{base}/data"));
    let offsets = read_u64(&storage, &format!("{base}/tile_offsets"));
    let indptr_array = Array::open(storage.clone(), &format!("{base}/indptr")).expect("indptr");
    let indptr: Vec<u32> = indptr_array
        .retrieve_array_subset_elements::<u32>(&indptr_array.subset_all())
        .expect("read indptr");
    let rows_plus_one = usize::try_from(indptr_array.shape()[2]).expect("rows");
    // Row deltas: the first index of each row as is, then differences (all < G).
    let mut deltas = indices.clone();
    for (tile, window) in offsets.windows(2).enumerate() {
        let start = usize::try_from(window[0]).expect("offset");
        let pointers = &indptr[tile * rows_plus_one..(tile + 1) * rows_plus_one];
        for row in pointers.windows(2) {
            let (a, b) = (start + row[0] as usize, start + row[1] as usize);
            for i in (a + 1..b).rev() {
                deltas[i] = indices[i] - indices[i - 1];
            }
        }
    }
    let split = |words: &[u32]| -> Vec<Vec<u32>> {
        words.chunks(chunk_entries).map(<[u32]>::to_vec).collect()
    };
    let (index_chunks, delta_chunks, data_chunks) = (split(&indices), split(&deltas), split(&data));
    let max_index = indices.iter().copied().max().unwrap_or(0);
    println!(
        "layer {layer}: nnz {}, K {chunk_entries}, max local index {max_index}",
        indices.len()
    );
    println!("| array | encoding | MB stored | ratio | decode s (1 thread) | GB/s decoded |");
    println!("|---|---|---|---|---|---|");
    for level in [1, 3, 6, 9] {
        let mut variants = vec![
            ("indices", encode("u32", &index_chunks, 4, false, level)),
            (
                "indices",
                encode("u32 shuffle", &index_chunks, 4, true, level),
            ),
            ("data", encode("4-byte", &data_chunks, 4, false, level)),
            (
                "data",
                encode("4-byte shuffle", &data_chunks, 4, true, level),
            ),
        ];
        if max_index <= u32::from(u16::MAX) {
            variants.push(("indices", encode("u16", &index_chunks, 2, false, level)));
            variants.push((
                "indices",
                encode("u16 shuffle", &index_chunks, 2, true, level),
            ));
            variants.push((
                "indices",
                encode("u16 row deltas", &delta_chunks, 2, false, level),
            ));
            variants.push((
                "indices",
                encode("u16 row deltas shuffle", &delta_chunks, 2, true, level),
            ));
        }
        for (array, variant) in &variants {
            let stored: usize = variant.chunks.iter().map(Vec::len).sum();
            let seconds = time_decode(variant, chunk_entries);
            println!(
                "| {array} | {} | {:.1} | {:.2} | {:.4} | {:.2} |",
                variant.name,
                stored as f64 / 1e6,
                variant.raw_bytes as f64 / stored as f64,
                seconds,
                variant.raw_bytes as f64 / seconds / 1e9
            );
        }
    }
}
