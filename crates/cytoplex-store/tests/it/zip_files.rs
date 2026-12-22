//! Hand-made zips for the tests of one-file stores (format.md §14), written from the zip
//! specification and not with the code they test.

// Test helpers may unwrap (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::path::Path;

/// One entry of a hand-made zip: what is written, right or wrong.
#[derive(Debug, Clone, Default)]
pub struct Entry {
    pub name: String,
    pub bytes: Vec<u8>,
    /// The compression method in the headers: 0 is none.
    pub method: u16,
    /// Unix permissions and file type.
    pub mode: u32,
    /// Give a wrong checksum.
    pub wrong_crc: bool,
}

/// Every file under `folder`, by name with `/`, in byte order of the names.
pub fn folder_entries(folder: &Path) -> Vec<Entry> {
    fn walk(root: &Path, folder: &Path, found: &mut Vec<Entry>) {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, found);
                continue;
            }
            let name = path.strip_prefix(root).unwrap().to_str().unwrap();
            found.push(Entry {
                name: name.replace('\\', "/"),
                bytes: std::fs::read(&path).unwrap(),
                ..Entry::default()
            });
        }
    }
    let mut found = Vec::new();
    walk(folder, folder, &mut found);
    found.sort_by(|left, right| left.name.cmp(&right.name));
    found
}

/// The zip of `entries`; with `zip64`, every size and position is in the 64-bit form.
pub fn zip(entries: &[Entry], zip64: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let mut list = Vec::new();
    let version: u16 = if zip64 { 45 } else { 10 };
    for entry in entries {
        let position = out.len() as u64;
        let size = entry.bytes.len() as u64;
        let crc = checksum(&entry.bytes) ^ u32::from(entry.wrong_crc);
        let small = |value: u64| if zip64 { u32::MAX } else { value as u32 };
        let mut common = Vec::new();
        common.extend(version.to_le_bytes());
        common.extend(0u16.to_le_bytes());
        common.extend(entry.method.to_le_bytes());
        common.extend([0, 0, 0x21, 0]);
        common.extend(crc.to_le_bytes());
        common.extend(small(size).to_le_bytes());
        common.extend(small(size).to_le_bytes());
        common.extend((entry.name.len() as u16).to_le_bytes());
        let extra = |values: &[u64]| {
            let mut extra = Vec::new();
            if zip64 {
                // A field of someone else first: readers skip it.
                extra.extend([0xfe, 0xca, 2, 0, 9, 9]);
                extra.extend(1u16.to_le_bytes());
                extra.extend((8 * values.len() as u16).to_le_bytes());
                extra.extend(values.iter().flat_map(|value| value.to_le_bytes()));
            }
            extra
        };

        let local = extra(&[size, size]);
        out.extend(0x0403_4b50u32.to_le_bytes());
        out.extend(&common);
        out.extend((local.len() as u16).to_le_bytes());
        out.extend(entry.name.as_bytes());
        out.extend(local);
        out.extend(&entry.bytes);

        let central = extra(&[size, size, position]);
        list.extend(0x0201_4b50u32.to_le_bytes());
        list.extend((3u16 << 8 | version).to_le_bytes());
        list.extend(&common);
        list.extend((central.len() as u16).to_le_bytes());
        list.extend([0; 6]);
        list.extend((entry.mode << 16).to_le_bytes());
        list.extend(small(position).to_le_bytes());
        list.extend(entry.name.as_bytes());
        list.extend(central);
    }
    let (start, len, count) = (out.len() as u64, list.len() as u64, entries.len() as u64);
    out.extend(list);
    let mut end = (count as u16, len as u32, start as u32);
    if zip64 {
        let record = out.len() as u64;
        out.extend(0x0606_4b50u32.to_le_bytes());
        out.extend(44u64.to_le_bytes());
        out.extend([45, 3, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        for value in [count, count, len, start] {
            out.extend(value.to_le_bytes());
        }
        out.extend(0x0706_4b50u32.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(record.to_le_bytes());
        out.extend(1u32.to_le_bytes());
        end = (u16::MAX, u32::MAX, u32::MAX);
    }
    out.extend(0x0605_4b50u32.to_le_bytes());
    out.extend([0; 4]);
    out.extend(end.0.to_le_bytes());
    out.extend(end.0.to_le_bytes());
    out.extend(end.1.to_le_bytes());
    out.extend(end.2.to_le_bytes());
    out.extend([0; 2]);
    out
}

/// CRC-32 as zips use it, bit by bit.
fn checksum(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg())
        })
    })
}

/// An entry as [`unzip`] finds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    pub name: String,
    /// Where its local header starts.
    pub at: u64,
    pub bytes: Vec<u8>,
}

/// The entries of the zip `bytes`, in the order of its list, after checking everything a zip
/// says twice, that nothing lies between the entries, and what format.md §14 fixes.
pub fn unzip(bytes: &[u8]) -> Vec<Found> {
    let int = |at: usize, len: usize| {
        bytes[at..at + len]
            .iter()
            .rev()
            .fold(0_u64, |value, &byte| value << 8 | u64::from(byte))
    };
    let end = bytes.len() - 22;
    assert_eq!(int(end, 4), 0x0605_4b50);
    let (mut count, mut len, mut start) = (int(end + 10, 2), int(end + 12, 4), int(end + 16, 4));
    let mut list_end = end as u64;
    if count == 0xffff || len == 0xffff_ffff || start == 0xffff_ffff {
        let locator = end - 20;
        assert_eq!(int(locator, 4), 0x0706_4b50);
        list_end = int(locator + 8, 8);
        let record = list_end as usize;
        assert_eq!(record + 56, locator);
        assert_eq!((int(record, 4), int(record + 4, 8)), (0x0606_4b50, 44));
        (count, len, start) = (
            int(record + 32, 8),
            int(record + 40, 8),
            int(record + 48, 8),
        );
        assert_eq!(int(record + 24, 8), count);
    }
    assert_eq!(start + len, list_end);
    // The 64-bit values of an extra field, for those of `sizes` that are all ones.
    let widen = |extra: usize, extra_len: usize, sizes: &mut [u64]| {
        if extra_len > 0 {
            assert_eq!(int(extra, 2), 1);
            assert_eq!(int(extra + 2, 2) as usize + 4, extra_len);
        }
        let mut at = extra + 4;
        for size in sizes.iter_mut().filter(|size| **size == 0xffff_ffff) {
            *size = int(at, 8);
            at += 8;
        }
        assert_eq!(at - extra, extra_len.max(4));
    };
    let mut found = Vec::new();
    let mut at = start as usize;
    for _ in 0..count {
        assert_eq!(int(at, 4), 0x0201_4b50);
        let (name_len, extra_len) = (int(at + 28, 2) as usize, int(at + 30, 2) as usize);
        let name = &bytes[at + 46..at + 46 + name_len];
        let mut sizes = [int(at + 20, 4), int(at + 24, 4), int(at + 42, 4)];
        widen(at + 46 + name_len, extra_len, &mut sizes);
        let [size, stored, local] = sizes;
        assert_eq!(size, stored);
        assert_eq!(
            (int(at + 10, 2), int(at + 12, 2), int(at + 14, 2)),
            (0, 0, 0x21)
        );
        assert_eq!(int(at + 38, 4) >> 16, 0o100_644);

        let header = local as usize;
        assert_eq!(int(header, 4), 0x0403_4b50);
        assert_eq!(bytes[header + 6..header + 18], bytes[at + 8..at + 20]);
        assert_eq!(int(header + 26, 2) as usize, name_len);
        assert_eq!(&bytes[header + 30..header + 30 + name_len], name);
        let local_extra = int(header + 28, 2) as usize;
        let mut sizes = [int(header + 18, 4), int(header + 22, 4)];
        widen(header + 30 + name_len, local_extra, &mut sizes);
        assert_eq!(sizes, [size, size]);
        let data = header + 30 + name_len + local_extra;
        let content = bytes[data..data + size as usize].to_vec();
        assert_eq!(int(at + 16, 4), u64::from(checksum(&content)));
        found.push(Found {
            name: String::from_utf8(name.to_vec()).unwrap(),
            at: local,
            bytes: content,
        });
        at += 46 + name_len + extra_len;
    }
    assert_eq!(at as u64, list_end);
    let mut places: Vec<_> = found
        .iter()
        .map(|entry| (entry.at, entry.bytes.len()))
        .collect();
    places.sort_unstable();
    let mut next = 0;
    for (at, len) in places {
        assert_eq!(at, next, "a gap before this entry");
        let header = at as usize;
        next = at + 30 + int(header + 26, 2) + int(header + 28, 2) + len as u64;
    }
    assert_eq!(next, start);
    found
}
