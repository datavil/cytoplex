//! Write a one-file store: an uncompressed zip, entry by entry (format.md §14).
//!
//! Does: append entries to a new file from several threads at once, each written once at its
//! final place; keep the order of the entries, and so the bytes of the file, the same on any
//! number of threads; stream an entry whose size is not known yet; read back an entry that
//! was written; and write the list of contents. Sizes, positions and counts that need 64 bits
//! get them (zip64).
//! Does not: compress, create, sync or rename the file (see `atomic_dir`), or read a finished
//! one (see `zip_index`).
//!
//! Order: whoever appends alone is placed at once. Layers written side by side take turns
//! ([`ZipWriter::start_turns`]) in rounds, one for each cell block: all batches of layer 0,
//! then all of layer 1, and so on. On one thread, which writes them in that order, none waits.
//! So the order depends only on what each layer writes for each cell block, not on threads or
//! on how the rows were batched. A batch that comes before its turn waits in memory,
//! compressed; no thread ever waits, which on a rayon pool could block for good.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{Error, ErrorKind, Result, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use rayon::prelude::*;
use zarrs::storage::Bytes;

use crate::positioned::write_all_at;
use crate::zip_index::{
    CENTRAL_SIGNATURE, END_SIGNATURE, END64_SIGNATURE, LOCAL_LEN, LOCAL_SIGNATURE,
    LOCATOR_SIGNATURE, ZIP64_EXTRA,
};

/// The value of a 32-bit field whose real value is in the 64-bit form.
const WIDE: u64 = u32::MAX as u64;
/// Length of a local header's extra field with 64-bit sizes.
const WIDE_EXTRA_LEN: u64 = 20;
/// The date of every entry, 1980-01-01, the first a zip can name: the bytes of a store do not
/// depend on when it was written (format.md §10.3).
const DATE: u16 = 0x0021;
/// Bytes a streamed entry gathers before it writes them.
const STREAM_BUFFER: usize = 1 << 20;

/// An entry that has its place in the file.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Placed {
    /// Where its local header starts.
    header: u64,
    /// Where its bytes start.
    pub data: u64,
    pub size: u64,
    pub crc: u32,
}

/// An entry to write: its name, bytes and their checksum.
type Item = (String, Bytes, u32);

/// What a layer does in its turns.
#[derive(Debug)]
enum Step {
    Batch(Vec<Item>),
    EndOfRound,
}

/// Bytes written before a flush in the background.
const FLUSH_BYTES: u64 = 64 << 20;

#[derive(Debug, Default)]
struct State {
    /// Where the next entry goes.
    end: u64,
    entries: BTreeMap<String, Placed>,
    /// What waits, of each of the layers that take turns.
    turns: Vec<VecDeque<Step>>,
    /// Whose turn it is.
    next: usize,
}

/// A zip being written to a new, empty file.
#[derive(Debug)]
pub(crate) struct ZipWriter {
    file: File,
    state: Mutex<State>,
    /// Bytes written since the last flush in the background began.
    unflushed: AtomicU64,
    /// That flush, running or done.
    flush: Mutex<Option<JoinHandle<()>>>,
}

impl ZipWriter {
    /// Write to `file`, new, empty and open for reading and writing.
    pub(crate) fn new(file: File) -> Self {
        Self {
            file,
            state: Mutex::default(),
            unflushed: AtomicU64::new(0),
            flush: Mutex::default(),
        }
    }

    /// The file, for reading an entry back.
    pub(crate) fn file(&self) -> &File {
        &self.file
    }

    /// The entry `name`, if it has its place already.
    pub(crate) fn entry(&self, name: &str) -> Option<Placed> {
        self.lock().entries.get(name).copied()
    }

    /// A thread that panicked fails the write it did, so the state is still whole.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Let `count` layers take turns, all of which end the same number of rounds, until the
    /// next call; with 0, everything is placed at once again.
    ///
    /// # Errors
    /// If something still waits for its turn: another thread writes layers to the same store
    /// now, or a write before failed. Nothing is dropped.
    pub(crate) fn start_turns(&self, count: usize) -> Result<()> {
        let mut state = self.lock();
        state.check_none_waits()?;
        state.turns = (0..count).map(|_| VecDeque::new()).collect();
        state.next = 0;
        Ok(())
    }

    /// Layer `layer` has nothing more to write in this round.
    pub(crate) fn end_round(&self, layer: usize) -> Result<()> {
        let mut state = self.lock();
        if let Some(turn) = state.turns.get_mut(layer) {
            turn.push_back(Step::EndOfRound);
        }
        let ready = state.take_ready()?;
        drop(state);
        self.write(&ready)
    }

    /// Append `batch` in its order, one after the other; for a `layer` that takes turns, once
    /// its turn comes.
    ///
    /// # Errors
    /// If a name is taken or too long, or the file cannot be written.
    pub(crate) fn append(&self, layer: Option<usize>, batch: Vec<(String, Bytes)>) -> Result<()> {
        let batch: Vec<Item> = batch
            .into_par_iter()
            .map(|(name, bytes)| {
                let crc = crc32fast::hash(&bytes);
                (name, bytes, crc)
            })
            .collect();
        let mut state = self.lock();
        let ready = match layer {
            Some(layer) if layer < state.turns.len() => {
                state.turns[layer].push_back(Step::Batch(batch));
                state.take_ready()?
            }
            _ => state.place(batch)?,
        };
        drop(state);
        self.write(&ready)
    }

    /// Write entries at their places, in parallel and outside the lock.
    fn write(&self, ready: &[(Placed, Item)]) -> Result<()> {
        let written: Vec<Result<()>> = ready
            .par_iter()
            .map(|(placed, (name, bytes, crc))| {
                let header = local_header(name, *crc, placed.size, placed.size >= WIDE);
                write_all_at(&self.file, &header, placed.header)?;
                write_all_at(&self.file, bytes, placed.data)
            })
            .collect();
        // The first error in the order of the entries, on any number of threads (R11).
        written.into_iter().collect::<Result<()>>()?;
        self.flush_behind(ready.iter().map(|(placed, _)| placed.size).sum());
        Ok(())
    }

    /// `written` more bytes were written; every [`FLUSH_BYTES`], start to flush them on a
    /// thread of their own, unless one still runs. Otherwise all of a large file waits in the
    /// system's cache for the end, which one thread then writes out. Only for speed: what fails
    /// here fails again in the sync before the rename (format.md §10.1).
    fn flush_behind(&self, written: u64) {
        if self.unflushed.fetch_add(written, Ordering::Relaxed) + written < FLUSH_BYTES {
            return;
        }
        let Ok(mut flush) = self.flush.try_lock() else {
            return;
        };
        if flush.as_ref().is_some_and(|running| !running.is_finished()) {
            return;
        }
        self.unflushed.store(0, Ordering::Relaxed);
        if let Ok(file) = self.file.try_clone() {
            let run = move || drop(file.sync_data());
            *flush = std::thread::Builder::new()
                .name("cytoplex-flush".to_owned())
                .spawn(run)
                .ok();
        }
    }

    /// Start the entry `name`, whose bytes are given piece by piece. Nothing else is written
    /// until the stream is finished or dropped.
    ///
    /// # Errors
    /// If the name is taken or too long.
    pub(crate) fn stream(&self, name: &str) -> Result<EntryStream<'_>> {
        let state = self.lock();
        state.check_name(name)?;
        Ok(EntryStream {
            file: &self.file,
            name: name.to_owned(),
            buffer: Vec::with_capacity(STREAM_BUFFER),
            crc: crc32fast::Hasher::new(),
            size: 0,
            data: state.end + LOCAL_LEN + name.len() as u64 + WIDE_EXTRA_LEN,
            state,
        })
    }

    /// Write the list of contents, which ends the file: the JSON files first, then the rest,
    /// each in byte order of the names (format.md §14).
    pub(crate) fn finish(&self) -> Result<()> {
        let state = self.lock();
        state.check_none_waits()?;
        let mut entries: Vec<_> = state.entries.iter().collect();
        entries.sort_by_key(|(name, _)| !name.ends_with(".json"));
        let mut list = Vec::new();
        for (name, placed) in &entries {
            central_header(&mut list, name, placed);
        }
        let list_len = list.len() as u64;
        end_records(&mut list, entries.len() as u64, state.end, list_len);
        write_all_at(&self.file, &list, state.end)?;
        // APFS keeps space it reserved past the end of a file that grew by scattered writes
        // (up to 6% of a store) until the file is cut shorter; to the same length does nothing.
        let size = state.end + list.len() as u64;
        self.file.set_len(size + 1)?;
        self.file.set_len(size)
    }
}

impl Drop for ZipWriter {
    /// The flush has the file open, and Windows neither renames nor deletes an open file.
    fn drop(&mut self) {
        let flush = self.flush.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Some(running) = flush.take() {
            let _ = running.join();
        }
    }
}

impl State {
    fn check_none_waits(&self) -> Result<()> {
        if self.turns.iter().any(|turn| !turn.is_empty()) {
            return Err(Error::other(
                "the layers of a one-file store were not written to their end, or by two \
                 writers at a time; write its modalities one after the other",
            ));
        }
        Ok(())
    }

    fn check_name(&self, name: &str) -> Result<()> {
        if self.entries.contains_key(name) {
            return Err(Error::new(
                ErrorKind::AlreadyExists,
                format!("'{name}' was already written"),
            ));
        }
        if name.len() > usize::from(u16::MAX) {
            return Err(Error::other(format!(
                "the name '{name}' is longer than 65535 bytes"
            )));
        }
        Ok(())
    }

    /// Give each entry of `batch` the next place.
    fn place(&mut self, batch: Vec<Item>) -> Result<Vec<(Placed, Item)>> {
        let mut ready = Vec::with_capacity(batch.len());
        for item in batch {
            self.check_name(&item.0)?;
            let size = item.1.len() as u64;
            let extra = if size >= WIDE { WIDE_EXTRA_LEN } else { 0 };
            let placed = Placed {
                header: self.end,
                data: self.end + LOCAL_LEN + item.0.len() as u64 + extra,
                size,
                crc: item.2,
            };
            self.end = placed.data + size;
            self.entries.insert(item.0.clone(), placed);
            ready.push((placed, item));
        }
        Ok(ready)
    }

    /// Give a place to every batch whose turn has come.
    fn take_ready(&mut self) -> Result<Vec<(Placed, Item)>> {
        let mut ready = Vec::new();
        while let Some(turn) = self.turns.get_mut(self.next) {
            match turn.pop_front() {
                Some(Step::Batch(batch)) => ready.extend(self.place(batch)?),
                // After the last layer comes the next round, in which layer 0 is first again.
                Some(Step::EndOfRound) => self.next = (self.next + 1) % self.turns.len(),
                None => break,
            }
        }
        Ok(ready)
    }
}

/// An entry written piece by piece. Dropped before [`EntryStream::finish`], it is no entry.
#[derive(Debug)]
pub(crate) struct EntryStream<'a> {
    file: &'a File,
    /// Held to the end: the next entry's place depends on this one's size.
    state: MutexGuard<'a, State>,
    name: String,
    buffer: Vec<u8>,
    crc: crc32fast::Hasher,
    /// Bytes written, without the buffer's.
    size: u64,
    data: u64,
}

impl Write for EntryStream<'_> {
    fn write(&mut self, bytes: &[u8]) -> Result<usize> {
        if self.buffer.len() + bytes.len() > STREAM_BUFFER {
            self.flush()?;
        }
        if bytes.len() >= STREAM_BUFFER {
            self.put(bytes)?;
        } else {
            self.buffer.extend_from_slice(bytes);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> Result<()> {
        let buffer = std::mem::take(&mut self.buffer);
        self.put(&buffer)?;
        self.buffer = buffer;
        self.buffer.clear();
        Ok(())
    }
}

impl EntryStream<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        self.crc.update(bytes);
        write_all_at(self.file, bytes, self.data + self.size)?;
        self.size += bytes.len() as u64;
        Ok(())
    }

    /// Write the entry's header, now that its size is known, and end it.
    pub(crate) fn finish(mut self) -> Result<()> {
        self.flush()?;
        let placed = Placed {
            header: self.state.end,
            data: self.data,
            size: self.size,
            crc: self.crc.clone().finalize(),
        };
        // The room for 64-bit sizes was left before the size was known.
        let header = local_header(&self.name, placed.crc, placed.size, true);
        write_all_at(self.file, &header, placed.header)?;
        self.state.end = placed.data + placed.size;
        let name = std::mem::take(&mut self.name);
        self.state.entries.insert(name, placed);
        Ok(())
    }
}

/// `value` in 32 bits, or the mark that it is in the 64-bit form.
fn narrow(value: u64) -> [u8; 4] {
    (value.min(WIDE) as u32).to_le_bytes()
}

/// The fields a local and a central header share, from the version to the name's length.
fn shared_fields(out: &mut Vec<u8>, name: &str, crc: u32, size: u64, wide: bool) {
    // Version 1.0 reads a stored entry, 4.5 the 64-bit form; bit 11 says the name is UTF-8.
    let version: u16 = if wide { 45 } else { 10 };
    let flags: u16 = if name.is_ascii() { 0 } else { 1 << 11 };
    out.extend(version.to_le_bytes());
    out.extend(flags.to_le_bytes());
    out.extend([0; 4]); // Not compressed; the time 00:00.
    out.extend(DATE.to_le_bytes());
    out.extend(crc.to_le_bytes());
    out.extend(narrow(size));
    out.extend(narrow(size));
    out.extend((name.len() as u16).to_le_bytes());
}

/// The header before an entry's bytes; `wide` gives its sizes in 64 bits.
fn local_header(name: &str, crc: u32, size: u64, wide: bool) -> Vec<u8> {
    let mut out = LOCAL_SIGNATURE.to_le_bytes().to_vec();
    shared_fields(&mut out, name, crc, if wide { WIDE } else { size }, wide);
    let extra = if wide { WIDE_EXTRA_LEN as u16 } else { 0 };
    out.extend(extra.to_le_bytes());
    out.extend(name.as_bytes());
    if wide {
        wide_extra(&mut out, &[size, size]);
    }
    out
}

/// The extra field with `values` in 64 bits.
fn wide_extra(out: &mut Vec<u8>, values: &[u64]) {
    out.extend(ZIP64_EXTRA.to_le_bytes());
    out.extend((8 * values.len() as u16).to_le_bytes());
    out.extend(values.iter().flat_map(|value| value.to_le_bytes()));
}

/// The entry's line in the list of contents.
fn central_header(out: &mut Vec<u8>, name: &str, placed: &Placed) {
    let mut wide = Vec::new();
    if placed.size >= WIDE {
        wide.extend([placed.size, placed.size]);
    }
    if placed.header >= WIDE {
        wide.push(placed.header);
    }
    let is_wide = !wide.is_empty();
    out.extend(CENTRAL_SIGNATURE.to_le_bytes());
    // Made on Unix, so the permissions below count.
    out.extend([45, 3]);
    shared_fields(out, name, placed.crc, placed.size, is_wide);
    let extra = if is_wide { 4 + 8 * wide.len() } else { 0 };
    out.extend((extra as u16).to_le_bytes());
    out.extend([0; 6]); // No comment; the first disk; not text.
    out.extend((0o100_644_u32 << 16).to_le_bytes());
    out.extend(narrow(placed.header));
    out.extend(name.as_bytes());
    if is_wide {
        wide_extra(out, &wide);
    }
}

/// The records after a list of `count` entries and `len` bytes that starts at `start`.
fn end_records(out: &mut Vec<u8>, count: u64, start: u64, len: u64) {
    if count >= u64::from(u16::MAX) || start >= WIDE || len >= WIDE {
        out.extend(END64_SIGNATURE.to_le_bytes());
        out.extend(44_u64.to_le_bytes()); // The rest of this record.
        out.extend([45, 3, 45, 0]);
        out.extend([0; 8]); // The first disk, twice.
        for value in [count, count, len, start] {
            out.extend(value.to_le_bytes());
        }
        out.extend(LOCATOR_SIGNATURE.to_le_bytes());
        out.extend([0; 4]);
        out.extend((start + len).to_le_bytes());
        out.extend(1_u32.to_le_bytes());
    }
    let narrow_count = (count.min(u64::from(u16::MAX)) as u16).to_le_bytes();
    out.extend(END_SIGNATURE.to_le_bytes());
    out.extend([0; 4]);
    out.extend(narrow_count);
    out.extend(narrow_count);
    out.extend(narrow(len));
    out.extend(narrow(start));
    out.extend([0; 2]);
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::Path;

    use zarrs::storage::byte_range::ByteRange;
    use zarrs::storage::{ReadableStorageTraits, StoreKey};

    use super::ZipWriter;
    use crate::store_storage::StoreStorage;

    fn writer(path: &Path) -> ZipWriter {
        let mut options = std::fs::OpenOptions::new();
        let file = options.read(true).write(true).create_new(true).open(path);
        ZipWriter::new(file.unwrap())
    }

    /// An entry of over 4 GB, and entries after it, at positions of over 4 GB. The large one
    /// is a hole in the file, so the test writes almost nothing.
    #[test]
    fn sizes_and_positions_over_4_gb_read_back() {
        let parent = tempfile::tempdir().unwrap();
        let path = parent.path().join("large.cpx");
        let zip = writer(&path);
        let size = 5_u64 << 30;
        let mut stream = zip.stream("large").unwrap();
        stream.size = size - 4;
        stream.write_all(b"last").unwrap();
        stream.finish().unwrap();
        let small = |name: &str| (name.to_owned(), name.as_bytes().to_vec().into());
        zip.append(None, vec![small("a"), small("b/c")]).unwrap();
        zip.finish().unwrap();
        assert!(path.metadata().unwrap().len() > size);

        let storage = StoreStorage::open(&path).unwrap();
        let key = |name: &str| StoreKey::new(name).unwrap();
        for name in ["a", "b/c"] {
            assert_eq!(storage.get(&key(name)).unwrap().unwrap(), name.as_bytes());
        }
        assert_eq!(storage.size_key(&key("large")).unwrap(), Some(size));
        let last = storage.get_partial(&key("large"), ByteRange::Suffix(4));
        assert_eq!(last.unwrap().unwrap(), b"last".as_slice());
    }

    /// Whoever is faster, the turns decide: a layer's whole round, then the next layer's.
    #[test]
    fn layers_take_turns_in_rounds() {
        let parent = tempfile::tempdir().unwrap();
        let zip = writer(&parent.path().join("turns.cpx"));
        zip.start_turns(2).unwrap();
        let write = |layer: usize, name: &str| {
            let batch = vec![(name.to_owned(), name.as_bytes().to_vec().into())];
            zip.append(Some(layer), batch).unwrap();
        };
        write(1, "b1");
        write(1, "b2");
        zip.end_round(1).unwrap();
        write(1, "b3");
        zip.end_round(1).unwrap();
        assert!(zip.entry("b1").is_none(), "it is layer 0's turn");
        assert!(zip.finish().is_err(), "nothing that waits is lost silently");
        assert!(zip.start_turns(2).is_err(), "nor by a second writer");
        write(0, "a1");
        assert!(zip.entry("a1").is_some() && zip.entry("b1").is_none());
        zip.end_round(0).unwrap();
        assert!(zip.entry("b2").is_some() && zip.entry("b3").is_none());
        write(0, "a2");
        zip.end_round(0).unwrap();
        let mut order: Vec<_> = ["a1", "b1", "b2", "a2", "b3"]
            .map(|name| zip.entry(name).unwrap().header)
            .to_vec();
        assert!(order.is_sorted(), "{order:?}");
        order.dedup();
        assert_eq!(order.len(), 5);
        assert!(zip.append(None, vec![("a1".into(), "x".into())]).is_err());
        zip.finish().unwrap();
    }
}
