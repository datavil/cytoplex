//! The list of contents of a one-file store: an uncompressed zip (format.md §14).
//!
//! Does: read the list at the end of a zip (its central directory, also in the 64-bit form)
//! through any [`ReadAt`], check it, and say where each entry's bytes lie, so a store is read
//! in place. Refuses, with what to do, a zip that is cut off or damaged, that is compressed,
//! or that holds the store inside one more folder.
//! Does not: decompress anything, read an entry (see `store_storage` and `remote_store`), or
//! write a zip (see `zip_writer`).

use std::collections::HashMap;
use std::sync::OnceLock;

use zarrs::storage::Bytes;

/// Signatures and fixed lengths of a zip's records.
pub(crate) const LOCAL_SIGNATURE: u32 = 0x0403_4b50;
pub(crate) const CENTRAL_SIGNATURE: u32 = 0x0201_4b50;
pub(crate) const END_SIGNATURE: u32 = 0x0605_4b50;
pub(crate) const END64_SIGNATURE: u32 = 0x0606_4b50;
pub(crate) const LOCATOR_SIGNATURE: u32 = 0x0706_4b50;
pub(crate) const LOCAL_LEN: u64 = 30;
const CENTRAL_LEN: usize = 46;
const END_LEN: u64 = 22;
const LOCATOR_LEN: u64 = 20;
const END64_LEN: u64 = 56;
/// The ID of the extra field with 64-bit sizes.
pub(crate) const ZIP64_EXTRA: u16 = 1;
/// The largest comment after a zip's end record.
const MAX_COMMENT: u64 = u16::MAX as u64;

/// Bytes at a position of one file or object.
pub(crate) trait ReadAt {
    /// The `len` bytes at `offset`; what failed otherwise, a range past the end included.
    fn read_at(&self, offset: u64, len: u64) -> std::io::Result<Bytes>;
}

/// Why a zip's list of contents cannot be used.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ZipProblem {
    /// The file could not be read.
    Io(String),
    /// The file is not a one-file store: what is wrong, and what to do.
    NotAStore(String),
}

/// One entry of the zip.
#[derive(Debug)]
pub(crate) struct ZipEntry {
    /// Where its local header starts.
    header: u64,
    /// Length of its bytes.
    pub size: u64,
    /// CRC-32 of its bytes.
    pub crc: u32,
    /// Where its bytes start, once its local header was read.
    data: OnceLock<u64>,
}

/// The entries of a zip by name, folders left out.
#[derive(Debug)]
pub(crate) struct ZipIndex {
    entries: HashMap<String, ZipEntry>,
    /// Where the list starts, which every entry ends before.
    list: u64,
}

impl ZipIndex {
    /// Read and check the list of contents of the `size` bytes behind `source`.
    pub(crate) fn read(source: &impl ReadAt, size: u64) -> Result<Self, ZipProblem> {
        let tail_len = size.min(END64_LEN + LOCATOR_LEN + END_LEN + MAX_COMMENT);
        let tail_at = size - tail_len;
        let tail = source
            .read_at(tail_at, tail_len)
            .map_err(|error| ZipProblem::Io(error.to_string()))?;
        let Some(end) = find_end(&tail) else {
            return Err(no_end(source, size));
        };
        let mut count = u64::from(u16_at(&tail, end + 10));
        let mut list_len = u64::from(u32_at(&tail, end + 12));
        let mut list = u64::from(u32_at(&tail, end + 16));
        let mut list_end = tail_at + end as u64;
        if count == u64::from(u16::MAX)
            || list_len == u64::from(u32::MAX)
            || list == u64::from(u32::MAX)
        {
            // The locator is right before the end record, and in the tail with it.
            let locator = end
                .checked_sub(LOCATOR_LEN as usize)
                .filter(|&at| u32_at(&tail, at) == LOCATOR_SIGNATURE);
            if let Some(locator) = locator {
                let at = u64_at(&tail, locator + 8);
                let record = part(source, (&tail, tail_at), at, END64_LEN, size)?;
                if u32_at(&record, 0) != END64_SIGNATURE {
                    return Err(damaged("its 64-bit end record is not where the zip says"));
                }
                count = u64_at(&record, 32);
                list_len = u64_at(&record, 40);
                list = u64_at(&record, 48);
                list_end = at;
            }
        }
        if list.checked_add(list_len).is_none_or(|end| end > list_end) {
            return Err(damaged("its list of contents is not where the zip says"));
        }
        let bytes = part(source, (&tail, tail_at), list, list_len, size)?;
        Self::parse(&bytes, count, list)
    }

    /// The entries in `bytes`, the list of `count` of them that starts at `list`.
    fn parse(bytes: &[u8], count: u64, list: u64) -> Result<Self, ZipProblem> {
        let cut = || damaged("its list of contents is incomplete");
        let mut entries = HashMap::new();
        let mut spans = Vec::new();
        let mut compressed = None;
        let mut rest = bytes;
        for _ in 0..count {
            if rest.len() < CENTRAL_LEN || u32_at(rest, 0) != CENTRAL_SIGNATURE {
                return Err(cut());
            }
            let (flags, method) = (u16_at(rest, 8), u16_at(rest, 10));
            let crc = u32_at(rest, 16);
            let name_end = CENTRAL_LEN + usize::from(u16_at(rest, 28));
            let extra_end = name_end + usize::from(u16_at(rest, 30));
            let entry_end = extra_end + usize::from(u16_at(rest, 32));
            if rest.len() < entry_end {
                return Err(cut());
            }
            let made_on_unix = rest[5] == 3;
            let mode = u32_at(rest, 38) >> 16;
            let mut sizes = [
                u64::from(u32_at(rest, 24)),
                u64::from(u32_at(rest, 20)),
                u64::from(u32_at(rest, 42)),
            ];
            let name = std::str::from_utf8(&rest[CENTRAL_LEN..name_end])
                .map_err(|_| damaged("a name in its list of contents is not UTF-8"))?;
            if !widen(&mut sizes, &rest[name_end..extra_end]) {
                return Err(damaged(&format!(
                    "the sizes of its entry '{name}' are missing"
                )));
            }
            rest = &rest[entry_end..];
            let [size, stored, header] = sizes;
            if name.ends_with('/') && size == 0 {
                continue;
            }
            // Bit 0 is encryption. Both are refused, with the same way out.
            if method != 0 || flags & 1 != 0 {
                compressed.get_or_insert_with(|| name.to_owned());
            } else if size != stored {
                return Err(damaged(&format!("the sizes of its entry '{name}' differ")));
            }
            if made_on_unix && mode & 0o170_000 == 0o120_000 {
                return Err(ZipProblem::NotAStore(format!(
                    "its entry '{name}' is a link, and a store holds none; write the store again"
                )));
            }
            let end = header
                .checked_add(LOCAL_LEN + name.len() as u64)
                .and_then(|start| start.checked_add(stored))
                .filter(|&end| end <= list)
                .ok_or_else(|| damaged(&format!("its entry '{name}' passes the end")))?;
            spans.push((header, end));
            let entry = ZipEntry {
                header,
                size,
                crc,
                data: OnceLock::new(),
            };
            if entries.insert(name.to_owned(), entry).is_some() {
                return Err(damaged(&format!("it holds '{name}' twice")));
            }
        }
        if !rest.is_empty() {
            return Err(damaged("its list of contents holds more than it says"));
        }
        spans.sort_unstable();
        if spans.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(damaged("two of its entries overlap"));
        }
        let index = Self { entries, list };
        if let Some(folder) = index.nested() {
            return Err(ZipProblem::NotAStore(format!(
                "it is a zip that holds the store inside the folder '{folder}'; unzip it, then \
                 make one file of that folder with cytoplex.pack"
            )));
        }
        if let Some(name) = compressed {
            return Err(ZipProblem::NotAStore(format!(
                "it is a compressed zip ('{name}'), and a one-file store is not compressed; \
                 unzip it, then make one file of the folder with cytoplex.pack"
            )));
        }
        Ok(index)
    }

    /// The folder at the top that holds the store, if the top itself does not.
    fn nested(&self) -> Option<&str> {
        if self.entries.contains_key("zarr.json") {
            return None;
        }
        let mut folders: Vec<&str> = self
            .entries
            .keys()
            .filter_map(|name| name.strip_suffix("/zarr.json"))
            .filter(|folder| !folder.contains('/') && self.is_store(folder))
            .collect();
        folders.sort_unstable();
        folders.first().copied()
    }

    /// Whether `folder` holds a `schema.json`, as a store's top does.
    fn is_store(&self, folder: &str) -> bool {
        self.entries.contains_key(&format!("{folder}/schema.json"))
    }

    /// The names of all entries, in byte order.
    pub(crate) fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.entries.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// The entry `name`.
    pub(crate) fn entry(&self, name: &str) -> Option<&ZipEntry> {
        self.entries.get(name)
    }

    /// Where the bytes of `entry`, named `name`, start. Reads its local header the first
    /// time: only that says how long it is.
    pub(crate) fn data_start(
        &self,
        source: &impl ReadAt,
        name: &str,
        entry: &ZipEntry,
    ) -> std::io::Result<u64> {
        if let Some(&start) = entry.data.get() {
            return Ok(start);
        }
        let header = source.read_at(entry.header, LOCAL_LEN)?;
        let start = entry.header
            + LOCAL_LEN
            + u64::from(u16_at(&header, 26))
            + u64::from(u16_at(&header, 28));
        if u32_at(&header, 0) != LOCAL_SIGNATURE
            || usize::from(u16_at(&header, 26)) != name.len()
            || start + entry.size > self.list
        {
            return Err(std::io::Error::other(format!(
                "the zip is damaged at its entry '{name}'"
            )));
        }
        Ok(*entry.data.get_or_init(|| start))
    }
}

/// Where the end record starts in `tail`, the last bytes of a file.
fn find_end(tail: &[u8]) -> Option<usize> {
    let last = tail.len().checked_sub(END_LEN as usize)?;
    (0..=last).rev().find(|&at| {
        u32_at(tail, at) == END_SIGNATURE
            && at + END_LEN as usize + usize::from(u16_at(tail, at + 20)) == tail.len()
    })
}

/// What a file without an end record is.
fn no_end(source: &impl ReadAt, size: u64) -> ZipProblem {
    if size == 0 {
        return ZipProblem::NotAStore("the file is empty".to_owned());
    }
    match source.read_at(0, size.min(4)) {
        Err(error) => ZipProblem::Io(error.to_string()),
        Ok(first) if first.len() == 4 && u32_at(&first, 0) == LOCAL_SIGNATURE => {
            damaged("it has no list of contents at its end, so it was probably cut off")
        }
        Ok(_) => ZipProblem::NotAStore(
            "it is a file, but not a one-file store (an uncompressed zip)".to_owned(),
        ),
    }
}

/// The `len` bytes at `offset` of a file of `size` bytes, from its `tail` if they are there.
fn part(
    source: &impl ReadAt,
    (tail, tail_at): (&Bytes, u64),
    offset: u64,
    len: u64,
    size: u64,
) -> Result<Bytes, ZipProblem> {
    if offset.checked_add(len).is_none_or(|end| end > size) {
        return Err(damaged("its list of contents is not where the zip says"));
    }
    match offset.checked_sub(tail_at) {
        // Both ends are in the tail, so they fit `usize`.
        Some(at) => Ok(tail.slice(at as usize..(at + len) as usize)),
        None => source
            .read_at(offset, len)
            .map_err(|error| ZipProblem::Io(error.to_string())),
    }
}

/// Replace every size of `sizes` that is all ones with the next 64-bit one of the `extra`
/// fields; false if one is missing.
fn widen(sizes: &mut [u64; 3], mut extra: &[u8]) -> bool {
    let mut wide: &[u8] = &[];
    while extra.len() >= 4 {
        let end = 4 + usize::from(u16_at(extra, 2));
        if end > extra.len() {
            break;
        }
        if u16_at(extra, 0) == ZIP64_EXTRA {
            wide = &extra[4..end];
        }
        extra = &extra[end..];
    }
    for size in sizes {
        if *size == u64::from(u32::MAX) {
            if wide.len() < 8 {
                return false;
            }
            *size = u64_at(wide, 0);
            wide = &wide[8..];
        }
    }
    true
}

fn damaged(problem: &str) -> ZipProblem {
    ZipProblem::NotAStore(format!(
        "the file is cut off or damaged: {problem}; copy or write it again"
    ))
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from(u16_at(bytes, at)) | u32::from(u16_at(bytes, at + 2)) << 16
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from(u32_at(bytes, at)) | u64::from(u32_at(bytes, at + 4)) << 32
}
