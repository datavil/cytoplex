# MinIO for the remote store tests: native binary on this Mac (task 2.8)

**Works:** `scripts/remote_store_tests.py` runs the `minio` on PATH (temporary data dir,
`--address 127.0.0.1:<free port>`). It creates the bucket with a hand-signed SigV4 `PUT` (no `mc`, no boto3) and runs
`tile_reader` and `remote_storage` with `CYTOPLEX_TEST_S3_*` set. Without it it prints
SKIPPED and exits 0; CI sets `CYTOPLEX_REQUIRE_MINIO=1` so it cannot skip there.

**CI (since Dec 23, 2026):** upstream is archived; its images (Docker Hub, quay.io) and
dl.min.io downloads are gone. `ci.yml` builds the pinned release with `go install
github.com/minio/minio@v0.0.0-20250422221226-0d7408fc9969` (the commit of
RELEASE.2025-04-22T22-12-26Z), which Go's module proxy keeps and its checksum database
verifies.

**Watch out:** on this Mac MinIO comes from Homebrew
(RELEASE.2025-10-15T17-29-55Z), a formula marked deprecated (upstream archived) that
Homebrew disables on **2027-02-17**. After that the full check silently SKIPs S3 locally:
build it with `go install` as CI does.

**Also:** object_store retries a dead endpoint for minutes; a wrong
`CYTOPLEX_TEST_S3_ENDPOINT` looks like a hang, not a failure. `Path::from(key)` encodes a
`%` again in the backend; use `Path::parse` for zarr keys.
