# Repo index and handover

A map of the cytoplex repository for an agent taking it over. It was written Dec 2, 2026 at
main `c8f4585`. The rules live in [AGENTS.md](AGENTS.md). This file says where things are
and where the work stands, and it does not repeat the rules.

## Read first, in this order

1. [AGENTS.md](AGENTS.md) is the contract: design rules R1–R12, the task protocol,
   orchestration, golden rules, naming, errors, architecture and the full check commands.
2. [Implementation Plan.md](Implementation%20Plan.md) holds the open tasks.
   [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md) holds the closed
   tasks with their notes.
3. [memory/README.md](memory/README.md) indexes the lessons learned, one file per
   lesson. Read the entries for the area you are about to touch.
4. [performance.md](performance.md) has every measurement, by task. The latest
   comparison with scanpy is
   [benchmarks/scanpy_workflow/profile_100k/REPORT.md](benchmarks/scanpy_workflow/profile_100k/REPORT.md).
5. [deviations.md](deviations.md) lists every place cytoplex differs from scanpy or anndata.

## What cytoplex is

cytoplex is a lazy, streaming single-cell analysis library written in Rust and used from
Python through PyO3. Chained methods on an `Atlas` build a plan, and nothing reads data
until a terminal (`collect`, `sink_zarr`, `sink_h5ad`, `pull`, `select`, `to_*`) runs it.
The data lives in cytoplex's own Zarr store, which `cytoplex.convert` creates from `.h5ad`, 10x
or Matrix Market files, or in an `.h5ad` file or AnnData `.zarr` folder that `cytoplex.scan` reads in place. Results match scanpy on the reference fixtures, and results are
bit-identical at any thread count (R11).

**Aim** (from the user): beat scanpy on an Apple Silicon Mac with 16 GB, in both speed
and peak memory. Other platforms keep building and passing their tests, but no Mac work
waits for them.

## Top level

| Path | What it is |
|---|---|
| [AGENTS.md](AGENTS.md) | The contract for every agent |
| [CLAUDE.md](CLAUDE.md) | Points Claude agents to AGENTS.md |
| [README.md](README.md) | The user-facing introduction with a pipeline example (checked by `tests/test_readme.py`) |
| [Implementation Plan.md](Implementation%20Plan.md) | The open tasks and milestones. Parsed by tests: see "Traps" |
| [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md) | Closed tasks, grouped by workstream, with notes |
| [performance.md](performance.md) | Benchmark results, one section per task |
| [deviations.md](deviations.md) | Deviations from scanpy and anndata |
| [feature-gaps.md](feature-gaps.md) | 38 features from sc-best-practices.org that cytoplex lacks, ranked. The top 8 became tasks 6.20–6.27 |
| [fable5.2.report.md](fable5.2.report.md) | A review of the plan made on Nov 11, 2026 (historical) |
| [CHANGELOG.md](CHANGELOG.md) | Keep a Changelog, newest first |
| [errors.toml](errors.toml) | The error registry: `CP-Exxx` codes, classes, message templates and hints. `crates/cytoplex-error` and `docs/errors.md` are generated from it |
| [llms.txt](llms.txt), [llms-full.txt](llms-full.txt) | The public API for agents, generated from the stubs by `scripts/llms_txt.py`. Never edit them by hand |
| `Cargo.toml`, `pyproject.toml`, `uv.lock`, `clippy.toml`, `.config/nextest.toml`, `.pre-commit-config.yaml` | Build, lint and test configuration |
| [zensical.toml](zensical.toml) | The docs site (Zensical), built from `docs/` staged by `scripts/docs_hooks.py` |

## Rust crates

The dependencies run top to bottom: `cytoplex-py` → `cytoplex-exec` / `cytoplex-plan` →
`cytoplex-core` / `cytoplex-store` → `cytoplex-error`.

| Crate | What it holds | Main files |
|---|---|---|
| `crates/cytoplex-error` | `CytoplexError`, generated from `errors.toml` | `lib.rs`, `registry.rs` |
| `crates/cytoplex-store` | The Zarr store layout, tile reads and writes, importers and exporters | Importers: `import_h5ad.rs` (`.h5ad` files and AnnData `.zarr` folders, over `import_file.rs`, `import_h5.rs`, `import_zarr.rs`), `import_10x.rs`, `import_mtx.rs`, `import_modalities.rs` (a 10x input split by feature type), `import_h5mu.rs` (MuData files), `import_convert.rs`. Tiles: `tile_reader.rs`, `layer_whole.rs` (a whole layer), `tile_encode.rs`, `tile_decode.rs`, `tiling.rs`. Writers: `store_writer.rs`, `copy_files.rs` and `reorder_cells.rs` (a modality copied as it is, or with its cells in another order), `h5ad_writer.rs` (12.8's streamed `.h5ad`), `export_h5ad*.rs`, `export_h5mu.rs` (MuData files, over the writers of `.h5ad`). Direct `.h5ad` scans (2.10): `atlas_source.rs`, `h5ad_source.rs`, `h5ad_layer.rs`, `h5_chunks.rs`, `h5_filters.rs`. Also `remote_store.rs`, `concat*.rs`, `image_io.rs` with `import_images.rs`, `export_images.rs` and `concat_images.rs` (tissue images), `store_version.rs` (formats 0.1 to 0.4) |
| `crates/cytoplex-core` | The schema, expressions, name resolution and handles | `schema.rs`, `expr*.rs`, `resolve.rs`, `suggest.rs` (suggestions for misspelled names), `qc_metric.rs`, `feature_ids.rs` |
| `crates/cytoplex-plan` | The logical plan, the optimizer, `explain`, `estimate` and plan JSON | `plan.rs`, `node.rs`, `optimize_*.rs` (predicate, projection, fusion, reuse), `physical_plan.rs`, `device_placement.rs`, `estimate*.rs`, `memory_limit.rs`, `result_memory.rs`, `explain.rs`, `plan_json.rs` with `plan_json.schema.json`, one file per step (`neighbors.rs`, `umap.rs`, `metacells.rs`, ...) |
| `crates/cytoplex-exec` | The streaming CPU executor and the algorithm implementations | Engine: `pipeline*.rs`, `block_stream.rs`, `cell_block_pool.rs`, `held_input.rs`, `held_store.rs`, `run_control.rs`, `sink.rs`. Steps: `qc.rs`, `hvg*.rs`, `pca*.rs` (`pca/gpu.rs`), `neighbors*.rs`, `connectivities.rs`, `leiden.rs`, `umap*.rs`, `tsne.rs` (`tsne_forces.rs`), `diffmap.rs` (`transition_matrix.rs`, `eigen_symmetric.rs`), `scale.rs`, `scrublet*.rs`, `metacells.rs`, `aggregate.rs`. SIMD kernels: `kernels/` |
| `crates/cytoplex-algo` | Algorithms that work on small data in memory: `rank_genes_groups` (t-test and Wilcoxon), `paga`, gene set enrichment and distributions | `rank_genes*.rs`, `paga.rs`, `gene_sets.rs`, `over_representation.rs`, `gsea.rs`, `distributions.rs` |
| `crates/cytoplex-gpu` | GPU kernels: CubeCL (Metal and wgpu) and CUDA bindings | `kernels*.rs`, `launch*.rs`, `probe.rs`, `device.rs`. The CUDA tasks (9.3, 9.4, 9.7, 9.11) are open |
| `crates/cytoplex-py` | The PyO3 bindings, kept thin | `atlas.rs`, `chain.rs`, `terminal.rs`, `sink_h5ad.rs`, `sink_modalities.rs`, `sink_h5mu.rs`, `to_anndata.rs`, `handoff.rs`. `bin/stub_gen.rs` generates `python/cytoplex/_cytoplex.pyi` |

Each crate's integration tests are in `crates/*/tests/` (`it/` plus single-file tests
such as memory limits and thread counts). Snapshot files are in
`crates/cytoplex-plan/tests/snapshots`.

## Python, tests, docs, tooling

| Path | What it is |
|---|---|
| `python/cytoplex/` | The package: `__init__.py`, `qc.py`, `dtypes.py`, `errors.py`, the AnnData and concat helpers, and the generated `_cytoplex.pyi` stubs. `_cytoplex.abi3.so` is the built extension (`uv sync` builds it) |
| `tests/test_*.py` | pytest suites for the API, the docs and README, plan JSON, reproducibility and properties |
| `tests/parity/` | `tolerances.toml`, the scanpy parity tolerance for each step. Every 6.x task must link its parity test here. `side_by_side.py` runs a step on scanpy and cytoplex at once, for `tests/test_scanpy_steps.py` and `tests/test_scanpy_workflows.py`; `edge_references.py` does so on the small awkward data of `tests/test_edge_cases.py` |
| `tests/fixtures/` | Fixture datasets (pbmc3k, synthetic data), the scanpy reference outputs and their hashes |
| `tests/upstream/` | Reference files of scanpy's and anndata's own tests, with their licences (`NOTICE.md`); `tests/test_upstream_*.py` holds the ported tests |
| `tests/typing/` | A pyright check of the typed expression API |
| `docs/` | The docs site: `format.md` (the store format spec), `errors.md` (generated), `accuracy.md` (its table is made from `tests/parity/tolerances.toml`), migration guides, `plotting.md`, `release.md` (the release checklist), and `tutorials/` (clustering and interop, each with runnable scripts) |
| `design/` | Design notes that are not on the docs site: `format-0.3.md`, the plan for store format 0.3 and several modalities (#51) |
| `scripts/agents_commands.py` | Runs the full check, the commands listed in AGENTS.md under "Commands". `--only TEXT` runs some of them; `--check-clean` also fails if the working tree changed |
| `scripts/` (others) | `llms_txt.py`, `stubs.py`, `docs_hooks.py` (mkdocs hooks that read the plan files), `error_registry.py`, `rust_tests.py`, `wheel_smoke.py`, `floor_tests.py` (the lowest numpy, polars and scipy), `release_version.py`, `remote_store_tests.py` |
| `benchmarks/suite/` | Task 10.3's benchmark suite against scanpy and rapids-singlecell: the clustering workflow, and the steps, data shapes and sizes of issue 78 (`steps.py`, `step_tasks.py`, `shapes.py`), with a baseline regression check (`baseline-darwin-arm64.json`) |
| `benchmarks/scanpy_workflow/` | One-off timing scripts. See [its README](benchmarks/scanpy_workflow/README.md); `interleave.py` is the fair-timing harness, and `profile_100k/` holds the latest report |
| `memory/` | Lessons learned, indexed in [memory/README.md](memory/README.md) |
| `.github/workflows/` | `ci.yml`, `benchmarks.yml` and `release.yml`. CI runs only on demand and on tags |
| `.claude/agents/bug-hunter.md` | The reviewer subagent (AGENTS.md rule 6) |
| `.claude/skills/verify/` | How to check a change through the real Python package on pbmc3k |

## Where the work stands

**The plan:** 118 tasks are done and 15 are open. Milestones M0–M4 are done. M5 waits
only for the release (10.6), which belongs to the user. M6 has 12.14 left (12.13 is
optional), and M7 has not started.

| Open task | What it is | Notes |
|---|---|---|
| 6.20–6.27 (M7) | Best-practice features: pseudobulk DE, Harmony, MAD-based outlier QC, Pearson residuals, deviance HVG, SoupX, feature-set scores, CellTypist | Done but for 6.24, deviance gene selection |
| 12.14 | Push feature selections down into the store read | Follows 10.4. Runs on a stored layer do it (issue 35); layers computed in the plan do not yet. Then choose the feature tile size `G` |
| 12.13 | PCA's held input kept on Metal | Optional and unscheduled. It costs peak memory |
| 9.3, 9.4, 9.7, 9.11 | CUDA PCA, GPU neighbours, GPU CI, DLPack from the device | Deferred. The Mac comes first |
| 10.6 | Release | The user's. Never push tags, release or publish to PyPI |

**Performance at 100k cells** (M4, 16 GB, Dec 2, 2026; details in the
[profile report](benchmarks/scanpy_workflow/profile_100k/REPORT.md)):

| Threads | cytoplex whole workflow | scanpy | cytoplex faster | cytoplex peak memory | scanpy peak memory |
|---|---|---|---|---|---|
| 1 | 29.6 s | 54.3 s | 1.8× | 2.2 GB | 6.8 GB |
| 10 | 11.3 s | 52.7 s | 4.6× | 2.4 GB | 6.8 GB |

The clusterings agree with an ARI of 1.0. Known weak spots, all candidates for new
tasks:

- From 4 to 10 threads the total barely improves. UMAP and Leiden get slower.
- At 10 threads cytoplex uses 82 CPU-seconds for an 11 s run.
- On one thread, QC, HVG and PCA are only on par with scanpy.
- The write step is slower, partly because cytoplex's output includes two extra layers.

## Working conventions (from the user)

These are in AGENTS.md or the plan, or were given by the user during sessions:

- **Commits:** commit straight to `main`, with no branches or PRs, and push after each
  task. Start each message with the task ID (`[12.14] ...`). Commit with
  `uv run git commit` so the hooks find the tools, and never bypass the hooks.
- **Before a commit:** only the task checks (AGENTS.md, "Task checks"), once. The full
  check, `uv run --no-project python scripts/agents_commands.py --check-clean`, takes about
  17 minutes of the whole machine: run it only when the user asks, and once before a
  release. It fails on a dirty tree.
- **Minimal resources:** one session building at a time, nothing run twice without a
  reason (AGENTS.md, "Cost discipline").
- **Accuracy:** no speed-up may cost accuracy. R11 requires bit-identical results at
  any thread count, and benchmarks are never gamed (golden rule 8).
- **Strategy:** each optimization task measures first, then proposes options. The
  agent picks routine options itself. Trade-offs against the user's goals (memory,
  accuracy, the store format, the public API) go to the user.
- **Benchmark sizes:** 200k cells is the upper end. Do not run 1M.
- **Timing on a busy machine:** never ask the user to close apps. Time with
  `benchmarks/scanpy_workflow/interleave.py`, which runs the configurations in turn,
  records CPU time and takes the lock `/Volumes/ZKT7/LIFE/dev/datavil/cytoplex-bench.lock`.
  Run builds under `nice -n 10` while timing runs.
- **One session at a time** builds or tests, in its own git worktree; then rebase, merge
  fast-forward only, and push.

## Machine notes (the user's Mac)

- Build with `CARGO_BUILD_JOBS=4`.
- Put scratch data on the ZKT7 volume, never in `/tmp`. The 100k data (counts `.h5ad`,
  store and outputs, about 3.7 GB) is in `/Volumes/ZKT7/LIFE/dev/datavil/cytoplex-100k/`.
- Release builds on macOS 27 need the macOS 26.5 SDK (`SDKROOT`), or `import cytoplex`
  fails. See [memory/macos_ld_linkedit_alignment.md](memory/macos_ld_linkedit_alignment.md).
- The extension is stale if any `crates/**/*.rs` is newer than
  `python/cytoplex/_cytoplex.abi3.so`. Rebuild with `uv sync --reinstall-package cytoplex`, and
  never run `uv run --no-sync` after `maturin develop`
  ([memory/build_single_path.md](memory/build_single_path.md)).

## Traps

- **The plan files are parsed by tests.** `tests/test_parity_suite.py` requires a
  `  - Parity:` line under every 6.x task, and `tests/test_docs_site.py` and
  `scripts/docs_hooks.py` read the plan too. After editing either plan file, run
  `uv run pytest -q $(grep -l "Implementation Plan" tests/*.py)` and the mkdocs
  command.
- **Generated files:** `llms.txt`, `llms-full.txt`, `python/cytoplex/_cytoplex.pyi`,
  `docs/errors.md` and the error crate are generated. Edit the source (Rust doc
  comments or `errors.toml`) and regenerate.
- **Don't pipe a check into `grep` and then commit.** The pipe hides the exit status
  ([memory/check_before_commit.md](memory/check_before_commit.md)).
- **scanpy timings:** numba compiles on its first run. Use `--warmup` with more than
  4,096 cells and take the median of 3.
