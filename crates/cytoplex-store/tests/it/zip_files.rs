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
