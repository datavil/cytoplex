//! Storage backends the reader test suite runs on (task 2.8), each with the store as a
//! folder and as one file (issue 75): the local filesystem,
//! HTTP (an in-process server with byte-range support, always on), and S3 (a MinIO or
//! other S3-compatible server, only when `CYTOPLEX_TEST_S3_ENDPOINT` is set).
//!
//! Each call to [`storage`] serves the store directory as it is at that moment: HTTP
//! serves the directory live, S3 uploads it to a fresh prefix of the test bucket. So a
//! test that edits files must call [`storage`] after editing.
//!
//! S3 settings, all read from the environment of the test run (set by
//! `scripts/remote_store_tests.py`, which starts MinIO):
//! `CYTOPLEX_TEST_S3_ENDPOINT` (`http://127.0.0.1:9000`), `CYTOPLEX_TEST_S3_BUCKET`,
//! `CYTOPLEX_TEST_S3_ACCESS_KEY_ID`, `CYTOPLEX_TEST_S3_SECRET_ACCESS_KEY`.

// Test helpers may unwrap (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cytoplex_store::{RemoteStorage, StoreStorage};
use object_store::ObjectStoreExt;
use object_store::aws::AmazonS3Builder;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::ReadableStorageTraits;

use crate::zip_files::{folder_entries, zip};

/// Any readable storage.
pub type Storage = dyn ReadableStorageTraits;

/// A backend of the reader test suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// `FilesystemStore` on the directory.
    Local,
    /// `StoreStorage` on a one-file store.
    LocalFile,
    /// `RemoteStorage` over HTTP from an in-process server.
    Http,
    /// As `Http`, for a one-file store.
    HttpFile,
    /// `RemoteStorage` over S3 (MinIO), when configured.
    S3,
    /// As `S3`, for a one-file store.
    S3File,
}

/// The backends to run: S3 only when `CYTOPLEX_TEST_S3_ENDPOINT` is set.
pub fn backends() -> Vec<Backend> {
    let mut backends = vec![
        Backend::Local,
        Backend::LocalFile,
        Backend::Http,
        Backend::HttpFile,
    ];
    if std::env::var_os("CYTOPLEX_TEST_S3_ENDPOINT").is_some() {
        backends.extend([Backend::S3, Backend::S3File]);
    } else if std::env::var_os("CYTOPLEX_TEST_REQUIRE_S3").is_some() {
        panic!("CYTOPLEX_TEST_REQUIRE_S3 is set but CYTOPLEX_TEST_S3_ENDPOINT is not");
    }
    backends
}

/// Storage for the store in `dir` on `backend`.
pub fn storage(backend: Backend, dir: &Path) -> Arc<Storage> {
    match backend {
        Backend::Local => Arc::new(FilesystemStore::new(dir).unwrap()),
        Backend::LocalFile => {
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), zip(&folder_entries(dir), false)).unwrap();
            // The open store keeps reading the file after it is deleted here.
            Arc::new(StoreStorage::open(file.path()).unwrap())
        }
        Backend::Http => Arc::new(open_http(&serve_http(Served::Folder(dir.to_owned())))),
        Backend::HttpFile => {
            let bytes = zip(&folder_entries(dir), false);
            let served = Served::Object(Arc::new(Mutex::new(bytes)));
            Arc::new(open_http(&serve_http(served)))
        }
        Backend::S3 => {
            let objects = folder_entries(dir)
                .into_iter()
                .map(|entry| (format!("/{}", entry.name), entry.bytes));
            Arc::new(upload_s3(objects.collect()))
        }
        Backend::S3File => {
            let bytes = zip(&folder_entries(dir), false);
            Arc::new(upload_s3(vec![(String::new(), bytes)]))
        }
    }
}

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"))
}

/// The store at the URL that [`serve_http`] gave.
pub fn open_http(url: &str) -> RemoteStorage {
    RemoteStorage::open(url, [("allow_http", "true")]).unwrap()
}

/// Upload objects, by what follows a fresh prefix, and open the store at it.
fn upload_s3(objects: Vec<(String, Vec<u8>)>) -> RemoteStorage {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let endpoint = env("CYTOPLEX_TEST_S3_ENDPOINT");
    let bucket = env("CYTOPLEX_TEST_S3_BUCKET");
    let key_id = env("CYTOPLEX_TEST_S3_ACCESS_KEY_ID");
    let secret = env("CYTOPLEX_TEST_S3_SECRET_ACCESS_KEY");
    let prefix = format!(
        "run-{}-{}-{}.cpx",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    );
    let store = AmazonS3Builder::new()
        .with_endpoint(&endpoint)
        .with_bucket_name(&bucket)
        .with_access_key_id(&key_id)
        .with_secret_access_key(&secret)
        .with_region("us-east-1")
        .with_allow_http(true)
        .build()
        .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        for (key, bytes) in objects {
            store
                .put(
                    &object_store::path::Path::from(format!("{prefix}{key}")),
                    bytes.into(),
                )
                .await
                .unwrap();
        }
    });
    RemoteStorage::open(
        &format!("s3://{bucket}/{prefix}"),
        [
            ("aws_endpoint", endpoint.as_str()),
            ("aws_access_key_id", key_id.as_str()),
            ("aws_secret_access_key", secret.as_str()),
            ("aws_region", "us-east-1"),
            ("allow_http", "true"),
        ],
    )
    .unwrap()
}

/// What the HTTP server gives out, as it is at each request.
#[derive(Clone)]
pub enum Served {
    /// The files of a store folder.
    Folder(PathBuf),
    /// One object, with a strong version tag.
    Object(Arc<Mutex<Vec<u8>>>),
}

impl Served {
    /// The bytes behind `/some/dir/store.cpx{rest}`.
    fn bytes(&self, rest: &str) -> Option<Vec<u8>> {
        match self {
            Self::Object(bytes) => rest.is_empty().then(|| bytes.lock().unwrap().clone()),
            Self::Folder(root) => {
                let relative = rest.strip_prefix('/')?;
                if relative
                    .split('/')
                    .any(|part| part == ".." || part.is_empty())
                {
                    return None;
                }
                std::fs::read(root.join(relative)).ok()
            }
        }
    }
}

/// Serve `root` over HTTP on a free local port (GET and HEAD, with single byte
/// ranges) until the test process ends. Returns the store URL.
pub fn serve_http(root: Served) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for connection in listener.incoming().flatten() {
            let root = root.clone();
            std::thread::spawn(move || {
                // A failed connection only fails the read that used it.
                let _ = handle(connection, &root);
            });
        }
    });
    format!("http://{address}/some/dir/store.cpx")
}

/// Answer the requests on one connection, keeping it alive between them.
fn handle(connection: TcpStream, root: &Served) -> std::io::Result<()> {
    let mut reader = BufReader::new(connection.try_clone()?);
    let mut writer = connection;
    loop {
        let mut request_line = String::new();
        if reader.read_line(&mut request_line)? == 0 {
            return Ok(());
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or_default().to_owned();
        let target = parts.next().unwrap_or_default().to_owned();
        let mut range = None;
        let mut wanted = None;
        loop {
            let mut header = String::new();
            reader.read_line(&mut header)?;
            let header = header.trim_end();
            if header.is_empty() {
                break;
            }
            if let Some((name, value)) = header.split_once(':') {
                if name.eq_ignore_ascii_case("range") {
                    range = Some(value.trim().to_owned());
                } else if name.eq_ignore_ascii_case("if-match") {
                    wanted = Some(value.trim().to_owned());
                }
            }
        }
        let found = target
            .strip_prefix("/some/dir/store.cpx")
            .and_then(|rest| root.bytes(rest));
        respond(&mut writer, &method, found, wanted, range.as_deref())?;
    }
}

fn respond(
    writer: &mut TcpStream,
    method: &str,
    found: Option<Vec<u8>>,
    wanted: Option<String>,
    range: Option<&str>,
) -> std::io::Result<()> {
    let status = |writer: &mut TcpStream, code: &str| {
        write!(writer, "HTTP/1.1 {code}\r\ncontent-length: 0\r\n\r\n")
    };
    let Some(found) = found else {
        return status(writer, "404 Not Found");
    };
    let tag = format!("\"{:x}\"", {
        let mut hasher = std::hash::DefaultHasher::new();
        std::hash::Hash::hash(&found, &mut hasher);
        std::hash::Hasher::finish(&hasher)
    });
    if wanted.is_some_and(|wanted| wanted != tag) {
        return status(writer, "412 Precondition Failed");
    }
    let size = found.len() as u64;
    let (start, end, partial) = match range.and_then(|range| range.strip_prefix("bytes=")) {
        None => (0, size, false),
        Some(spec) => {
            let (from, to) = spec.split_once('-').unwrap_or((spec, ""));
            let bounds = match (from.parse::<u64>().ok(), to.parse::<u64>().ok()) {
                (Some(from), Some(to)) => Some((from, (to + 1).min(size))),
                (Some(from), None) => Some((from, size)),
                (None, Some(suffix)) => Some((size.saturating_sub(suffix), size)),
                (None, None) => None,
            };
            match bounds {
                Some((from, to)) if from < to => (from, to, true),
                _ => {
                    return write!(
                        writer,
                        "HTTP/1.1 416 Range Not Satisfiable\r\ncontent-range: bytes */{size}\r\ncontent-length: 0\r\n\r\n"
                    );
                }
            }
        }
    };
    let length = end - start;
    if partial {
        write!(
            writer,
            "HTTP/1.1 206 Partial Content\r\ncontent-range: bytes {start}-{}/{size}\r\n",
            end - 1
        )?;
    } else {
        write!(writer, "HTTP/1.1 200 OK\r\n")?;
    }
    write!(
        writer,
        "content-length: {length}\r\netag: {tag}\r\naccept-ranges: bytes\r\n\r\n"
    )?;
    if method == "GET" {
        writer.write_all(&found[start as usize..end as usize])?;
    }
    writer.flush()
}
