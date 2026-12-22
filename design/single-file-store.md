# A `.cpx` store as a single file: a proposal

Status: accepted in part, Dec 22, 2026. Issue
[#75](https://github.com/datavil/cytoplex/issues/75) is the plan and wins where the two differ:
an uncompressed zip, the same `.cpx` name, written directly and by default from 0.4.0 (not 0.3.0,
as proposed below), with `layout="folder"` on request, `cp.pack` and `cp.unpack`. It is built:
[format.md §14](../docs/format.md#14-a-store-in-one-file) is the specification. It has its own zip code
(`zip_index.rs`, `zip_writer.rs`) instead of an existing crate, to write shards in parallel and to
say what is wrong with a damaged file. The text below is the proposal as written on Dec 20, 2026.

**In short**

- Today a `.cpx` store is a folder. A small analysed dataset of 8,785 cells is already 184 files
  in 111 folders. That makes it awkward to upload, email or open, and a copy that lost a file can
  give wrong numbers without an error (§2).
- **Recommendation: allow a store to be one uncompressed zip file, with the same `.cpx` name and
  the same contents, and read it in place.** Nothing is unpacked to use it. Folder stores keep
  working.
- It costs almost nothing in speed or size: the zip was 0.03% larger than the folder, and reading
  from it was no slower (§5).
- The contents do not change, so it needs no new format version. Any unzip tool turns the file
  back into a folder that cytoplex 0.2.x can read.
- It is separate from the 0.3 plan, but the code that opens stores should be changed **before**
  0.3 adds modalities (§7).
- The main decision is whether cytoplex should *write* single files by default. I recommend yes,
  from 0.3.0.

Every claim below is marked where it matters: **measured** (run for this proposal), **code**
(read in this repository), **documented** (a linked source) or **estimate** (my judgement).

## 1. What a store is on disk today

A folder that follows Zarr v3, plus four plain files: `cells.parquet`, `genes.parquet`,
`schema.json` and `provenance.json` ([format.md §2](../docs/format.md)). Each matrix layer is cut
into files ("shards") of about a million values.

| Store | Files | Size | Source |
| --- | --- | --- | --- |
| 8,785 cells, counts only | 47 | 24 MB | measured |
| The same after a full workflow (3 layers, PCA, UMAP, graphs) | 184, in 111 folders | 95 MB | measured |
| 50,000 cells, 71 million values, one layer | about 160 | | estimate |
| 200,000 cells, 285 million values, one layer | about 610 | | estimate |
| 1,000,000 cells, 1.4 billion values, one layer | about 3,000 | | estimate |

The estimates count two files per 1,048,576 values and one per 4,096 cells, plus about 14 fixed
files. The same rule gives 47 for the first row. Three layers need about three times as many.

Two facts from the code matter for everything below:

- **Stores are never changed in place.** Every sink, `convert` and `concat` writes a whole new
  store, so a container that is poor at editing loses nothing.
- **Every matrix read is already "these bytes of that file".** The tile reader works on any
  storage that can answer this; the S3 and HTTP reader uses the same interface.

## 2. What "like a single file" means for a user

| Action | `.h5ad` | `.cpx` folder today | Single-file `.cpx` |
| --- | --- | --- | --- |
| Pass one path to `cp.scan` | Yes | Yes | Yes |
| Copy or delete in a terminal | `cp`, `rm` | Needs `cp -R`, `rm -r` | `cp`, `rm` |
| Move or rename on one disk | Instant | Instant | Instant |
| Copy to another disk or a server | One transfer | Hundreds or thousands of small ones; can stop halfway | One transfer |
| Upload in a browser, attach to an email | Yes, within size limits | Usually refused, or must be zipped first | Yes, within size limits |
| Put on Zenodo | Yes | Over the 100-file limit once analysed | Yes |
| Share by one web link | Yes | No | Yes, as a download |
| Double-click | No app knows it | Opens a folder of internals | No app knows it |
| Damage by accident | Hard | Easy: one can delete or move a file inside | Hard |
| Look inside without cytoplex | HDF5 tools | File manager, Zarr and Parquet tools | Unzip tools, Zarr tools |
| Sync or back up after a change | Whole file again | Only files that changed | Whole file again |

By place (documented where linked, otherwise an estimate):

- **macOS.** Finder treats `.cpx` as an ordinary folder (measured).
- **Windows.** The same. Copying many small files is slow, and deep paths can hit the old
  260-character limit.
- **Cloud and web.** Zenodo takes
  [at most 100 files and suggests a zip above 20](https://help.zenodo.org/docs/deposit/manage-files/).
  A GitHub release takes [files under 2 GiB](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases),
  not folders. Gmail attachments stop at [25 MB](https://support.google.com/mail/answer/6584).
- **Shared clusters.** Many limit the number of files. Aalto University's cluster gives
  [one million by default and explains why small files are slow there](https://scicomp.aalto.fi/triton/usage/smallfiles/).
  A few stores are fine; a lab with hundreds of samples can notice it.

### A damaged copy can give wrong numbers

This is the strongest argument I found, and it was not part of the question. I deleted one file
from a copy of the 47-file store and read it with 0.2.1 (measured):

| Missing file | Result |
| --- | --- |
| One shard of `layers/counts/data` | **No error.** The sum of all counts was 125,251,749 instead of 135,888,111 |
| One chunk of `embeddings/X_umap` | **No error.** 4,096 cells sit at (0, 0) |
| One file of `indices`, `indptr` or `tile_offsets` | `CP-E107`, as it should be |

Zarr reads a missing file as zeros, so an interrupted copy or a partial sync can go unnoticed. A
zip keeps its list of contents at the end. A cut-off file has no list and does not open
(measured with half a file).

Folder stores need their own fix whatever is decided here. It can be small: a layer never stores
a zero (format.md §4.6), so a zero in `data` already proves that something is missing.
Embeddings would need another check, because a whole chunk of zeros is allowed there.

## 3. How other formats solved it

| Format | Solution |
| --- | --- |
| [OME-Zarr RFC-9](https://ngff.openmicroscopy.org/rfc/9/index.html) (microscopy) | A zip with its own extension, `.ozx`: no zip compression, shards, `zarr.json` files first. Folders stay for large data. In review: reviewers said accept, minor changes and major changes |
| [10x Xenium](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/3.4/advanced/xoa-output-zarr) | Ships results as `cells.zarr.zip`, `analysis.zarr.zip` and others |
| [Zarr for Python](https://github.com/zarr-developers/zarr-python/blob/main/docs/user-guide/storage.md) | `ZipStore` reads and writes zips, but cannot delete entries. The [specification](https://github.com/zarr-developers/zarr-specs/pull/311) is still an open draft |
| [anndata](https://anndata.readthedocs.io/en/stable/release-notes/index.html) | `.h5ad` is the single file. Given the path of an `.zarr.zip`, it only suggests the class to use |
| [Pages, Numbers, Keynote](https://support.apple.com/en-us/119883) | Single file by default, a macOS package as the option. Apple warns that packages can be damaged by email or browser uploads |
| [PMTiles](https://github.com/protomaps/PMTiles/blob/main/spec/v3/spec.md) (maps) | Its own container with an index near the start, made for web reads |
| [SQLite archive](https://www.sqlite.org/sqlar.html) | Files stored as rows of a database |

The two with our exact problem, a Zarr folder that users want as a file, OME-Zarr and Xenium,
both chose zip.

## 4. The options

**A. Uncompressed zip, read in place (recommended).** The same files, packed one after the other
with a list at the end. The contents are already compressed, so the zip does not compress again.
Any part can then be read directly at its position.

**B. Our own container with an index at the end.** The same idea as A with a format we define.
The index can be smaller and quicker to read from the web. No existing tool could open the file,
and we would have to specify and maintain it.

**C. HDF5.** A new layout inside an HDF5 file, such as `.h5ad` uses. Python, R, Julia and MATLAB
can open HDF5. But it is a second store format next to the Zarr one: tables, shards and the
remote reader would all need a new version. The HDF5 library also lets only one thread in at a
time; cytoplex already works around that to read `.h5ad` files.

**D. SQLite file.** Safe to edit in place, but stores do not need that. It adds a database
library, remote reading is hard, and SQLite's own tests found that pieces above about 100 KB
[read faster from separate files](https://www.sqlite.org/intern-v-extern-blob.html). Ours are
mostly larger.

**E. Keep the folder and make macOS show it as a file.** macOS calls this a
[package](https://developer.apple.com/library/archive/documentation/CoreFoundation/Conceptual/CFBundles/AboutBundles/AboutBundles.html).
It needs an installed app that claims `.cpx`, or a hidden flag on every store. I tested the flag:
Finder respects it, and it survives `mv` and `cp -R`, but `rsync`, `zip` and `tar` dropped it
(measured). It does nothing on Windows, Linux or the web, and the files are still many.

**F. Keep the folder, add `cp.pack` and `cp.unpack`.** The least work. The user must remember to
pack before sharing, and the other side must unpack before reading. If `scan` also reads the
packed file, this is the first half of A.

**G. Do nothing new, and share with `sink_h5ad`.** It works today and scanpy can read the result.
But it is a conversion: the same data took 382 MB instead of 95 MB (measured, `sink_h5ad` does
not compress), and cytoplex does not read embeddings or graphs back from `.h5ad` yet
([#57](https://github.com/datavil/cytoplex/issues/57)).

**Also considered:** tar has no list of contents, so finding a part means scanning the file.
Disk images such as SquashFS must be mounted.

### Comparison

| | Folder today | **A. Zip** | B. Own container | C. HDF5 | D. SQLite | E. macOS package | F. Pack command only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| One file everywhere | No | **Yes** | Yes | Yes | Yes | Only in Finder | After packing |
| Reading a few genes or cells | Good | **Same** (measured) | Same | Similar | Probably slower | Same | Must unpack first |
| Parallel reading | Yes | **Yes** (measured) | Yes | Only by going around the library | Limited | Yes | Yes |
| Parallel writing | Yes | **Compress in parallel, append in order** | As A | One thread writes | One thread writes | Yes | Yes |
| Streaming, low memory | Yes | **Yes** | Yes | Yes | Yes | Yes | Yes |
| Extra disk while writing | None | **None, or 2x in the first version** (§6) | None | None | None | None | 2x |
| Replacing a store safely | Two renames, with a gap | **One rename, no gap** | One | One | One | Two | Two |
| Cut-off copy noticed | Not always (§2) | **Yes** | Yes | Usually | Usually | Not always | Once packed |
| Change one part in place | Not done | **Not practical** | Not practical | Possible | Good | Not done | Not done |
| Remote reading | In the Rust layer, not yet from Python | **Same code, one link** | Same | Hard | Hard | As folder | No |
| Opened by other tools | Zarr, Parquet | **Unzip, Zarr for Python** | None | HDF5 tools | SQLite | Zarr, Parquet | As folder |
| Holds 0.1 and 0.2 stores unchanged | Yes | **Yes** (0.2 measured) | Yes | No, must convert | Yes | Yes | Yes |
| New dependency | None | **A zip reader and writer, or our own code** | None | None | SQLite | A Mac app | A zip writer |
| Work (S, M, L as in the 0.3 plan) | None | **M + M, then M** | L | L or more | L | M, Mac only | S to M |

Unmarked cells are estimates from the code and the documentation.

## 5. What I measured

With the installed 0.2.1, the 95 MB store above and small scripts. The computer was busy with
other work, so only clear differences count. No cytoplex code was changed.

| Question | Result |
| --- | --- |
| Size | The zip is 24 KB (0.03%) larger than the 184 files together |
| Packing | 32 ms, about 3 GB/s. Unpacking 63 ms. Files in memory, not forced to disk: a large store will be limited by the disk |
| 494 scattered reads of one layer, 1 thread | Folder 20 µs each, zip 6 µs |
| The same, 8 threads | Folder 27 µs each, zip 12 µs |
| Same input packed twice | The same bytes, with fixed dates and order |
| Unpacked again | Identical to the original, byte for byte |
| `zarr` for Python on the zip | Reads it; five arrays compared equal |
| Polars on `cells.parquet` inside the zip | Reads it; equal |
| 0.2.1 given a single-file `.cpx` | Refuses it with `CP-E110`, "Not a directory". Clear enough, though its hint does not help |

The zip is quicker per read because the file is opened once, not for every read. This is not a
reason to expect faster analyses: it saves about 7 ms per layer, and decompression takes far
longer. The finding is only that a zip is **not slower**.

Not measured: network disks, S3, Windows, stores above 4 GB, and cytoplex itself reading a zip,
because that needs the feature first.

## 6. The recommended design

**The file.** `pbmc.cpx` is either a folder or a file. `cp.scan` looks at which one it is. Inside
the file are exactly the paths of format.md §2, starting with the root `zarr.json`. The rules
follow RFC-9:

- no zip compression, and the 64-bit zip form when the size or number of entries needs it;
- `zarr.json` at the top, not inside another folder;
- the JSON files first in the list, then a fixed order and fixed dates, so that the same store
  gives the same bytes (R11; `run` in `provenance.json` varies as it does today);
- no zip inside a zip.

**The name.** Keep `.cpx`. With `.cpx.zip`, a double-click would unpack the file, and users would
have to learn two names.

**A zip made by hand.** Compressing a store in Finder puts everything inside one more folder and
may compress it. `scan` should refuse it with a message that says how to fix it.

**Writing.** A sink has to produce the same file on any number of threads, so it compresses in
parallel and appends in a fixed order. Every shard is already built whole in memory before it is
written, so its size is known in time.

- *First version:* write the folder to a temporary place as today, then pack it. Simple, but it
  writes everything twice and needs room for two copies for a moment.
- *Later version:* append directly. It holds one batch of compressed shards per layer, which I
  expect to be tens of MB at most (estimate).

**Safety.** The file is written under a temporary name and renamed, as `sink_h5ad` does
(`atomic_file.rs`). This is safer than today's folder overwrite, where a crash between two
renames leaves nothing at the target and the old store under a hidden name (format.md §10.1). One
gap to close: `atomic_file.rs` does not clean up after a killed process, while the folder writer
does.

**Replacing a store while it is read.** On macOS and Linux, an open file keeps its old contents
after it is replaced, so a reader that holds it open sees one consistent version. Windows needs a
test.

**Dependencies.** [`zarrs_zip`](https://docs.rs/crate/zarrs_zip/0.5.2) reads zips for the Zarr
library we use. It supports our version, concurrent reads and starting at a folder inside the zip
(documented). It adds seven crates to ours, some of them for old zip variants we would never
write, and it reads 30 extra bytes before each read, which is one more request per read on S3.
Our own reader for uncompressed zips is the alternative. The writer needs the `zip` crate or our
own code. I would start with the existing crates and replace them only if a measurement says so.

### Steps

| Step | Size | Result |
| --- | --- | --- |
| 1. One way to open a store: a place (folder or file) plus a path inside it. `scan` reads both | M | Single files can be read |
| 2. `cp.pack(folder, file)` and `cp.unpack(file, folder)` | S to M | Single files can be made; any existing store can be shared |
| 3. `sink_zarr`, `convert`, `concat` and `from_anndata` write a single file on request; overwrite checks for both forms | M | No separate packing step |
| 4. Append directly, without the temporary folder | M | No double writing |
| 5. Single file by default, if decided (§8) | S | `.cpx` behaves like `.h5ad` |

Step 1 is most of the risk. A text search finds up to 18 source files in three crates that use a
store's folder path today. The matrix reader is general already; tables, `schema.json`,
`provenance.json`, embeddings, graphs, `concat` and the `.h5ad` export are not. Steps 1 and 2
alone already solve sharing.

## 7. How it fits the 0.3 plan

**Independent of the format version.** Format 0.3 changes what is in a store. This changes what
it is wrapped in. A 0.1, 0.2 or 0.3 store can be a folder or a file, and packing never changes
`format_version`. `format.md` gains a section on the container, and its definition of a store
("a directory") changes.

**But the order matters.** The [0.3 plan](format-0.3.md) puts modalities in
`modalities/<name>/` and opens each one as a complete store:

1. Inside a single file there is no folder path such as `cite.cpx/modalities/rna`. Step 1 above
   gives "this store, at this path inside it", which is also what `Atlas.modality(name)` needs.
   It should come **before steps 6 and 7 of the 0.3 plan**; otherwise that code is written twice.
2. A saved plan records the path it scanned. For a modality it must also record the name.
3. A store with modalities has several times as many files, so it gains the most from this.

The multimodal work is on hold, so steps 1 and 2 could go first. They could be in a 0.2.x
release, since folder stores stay as they are. A new default (step 5) fits 0.3.0: older versions
cannot read that release's stores anyway, so users adapt once.

## 8. Decisions for the user

| # | Question | Recommendation | Trade-off |
| --- | --- | --- | --- |
| 1 | Which container? | **Uncompressed zip (A)** | B is a little leaner for web reads, but no other tool opens it |
| 2 | What do sinks and `convert` write by default? | **A single file, from 0.3.0.** Folder on request | This is what makes `.cpx` behave like `.h5ad`. It breaks scripts that look inside the folder, and sync or backup tools copy the whole file after each change. The careful choice is to keep the folder as default and offer the file |
| 3 | One name or two? | **`.cpx` for both** | A separate name shows the form at a glance, but changes every path when a store is packed |
| 4 | How is it asked for? | **`cp.pack` and `cp.unpack`, plus one `layout="file"` or `"folder"` argument** on the writers | New public names. `sink_zarr` keeps its name, as the contents are still Zarr |
| 5 | When? | **Steps 1 and 2 before the modalities; step 5 with 0.3.0, after step 4** | Later is possible, but the modality code would then be changed twice |
| 6 | Should folder stores report missing files (§2)? | **Yes, soon, as a bug of its own** | A small check while reading. It does not depend on the other answers |

If only one thing is wanted now, take steps 1 and 2. They add sharing, change no default and
leave every later choice open.

## 9. To check while building

- Single files above 4 GB, and with more than 65,535 entries, in common unzip tools.
- Speed on a network disk and on S3, where the number of requests counts more than here.
- Replacing a file on Windows while another process reads it.
- Peak memory and time of step 4 against today's `sink_zarr`, under the usual benchmark rules.
- The default sink must not get slower. If step 4 cannot match the folder writer, decision 2
  should be looked at again.
