# cytoplex — Implementation Plan

Nov 6, 2026 · @Zafer Kosar

## 0. How to use this plan

Ticked tasks live in [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md), grouped by workstream, with their notes. When you tick a task, move it there (under its workstream, in ID order) and add its ID to that workstream's "Done" line here. A `Depends` entry is satisfied when the task is in the Done file.

cytoplex is built in 10 workstreams of numbered tasks. An agent takes one unblocked task, finishes it until its **Done when** check passes, then ticks it.

**Aim** (decided by the user, Nov 27, 2026): the first goal is a proof of concept that beats scanpy on an Apple Silicon Mac, in speed and in peak memory, preferably many times over. Other platforms (Linux, Windows, NVIDIA through CUDA, other GPUs through wgpu's Vulkan and DX12) are secondary: they keep building and passing where they are tested, but no Mac task waits for them.

**Task protocol**

- IDs such as `3.4` never change. New tasks take the next free number; dropped tasks stay, struck through.
- Start a task only when every task under its **Depends** is ticked.
- One task = one commit on `main` (no task branches or PRs; decided by the user, Nov 6, 2026). Commit messages start with the ID: `[3.4] feature resolver`.
- A task is done when its **Done when** check and its task checks (AGENTS.md "Task checks") pass, not before. The full check runs only when the user asks and before a release (decided by the user, Dec 14, 2026). CI runs only on demand and on release tags, not on every push (decided by the user, Nov 7, 2026).
- Reviews cite a rule by its number (`R5`). If a task is unclear, add an open question under it instead of guessing.

**Design rules** (cite as R1–R12)

- **R1 Lazy by default.** Only `collect`, `sink_*`, `pull`, `select` and `to_*` read the matrix.
- **R2 Immutable, no views.** Every method returns a new plan; every `to_*` returns a copy the caller owns.
- **R3 One return type per function.** No `Union` returns; one feature still comes back as a `pl.DataFrame`.
- **R4 Named axes.** `cells` and `features`; no `__getitem__`, no `.X`, no `obs`/`var`.
- **R5 Typed expressions.** `CellExpr` and `FeatureExpr` never mix; mixing them fails when the plan is built. `col(...)` takes the axis it is used on.
- **R6 Names fixed at plan build.** A short name is resolved once and stored in full (`log1p:CD3E`).
- **R7 No hidden state.** Layer, seed, device and memory limit are arguments; there are no global settings.
- **R8 No implicit dense arrays.** Dense output only through `to_dense(max_bytes=...)`.
- **R9 Zeros are not nulls.** An absent sparse value is 0, missing metadata is null, a removed feature raises an error.
- **R10 Coded errors.** Every error has a stable `CP-Exxx` code and a suggested fix.
- **R11 Deterministic.** The same input, plan and seed give identical output on any number of threads.
- **R12 Documented surface.** Every public item has a NumPy docstring, a `.pyi` stub and a runnable example.

**Code style**

- Rust: `rustfmt`, `clippy -D warnings`. `unsafe` only in `cytoplex-exec` kernels and `cytoplex-gpu`, each block with a `// SAFETY:` note.
- Python: `ruff format`, `ruff check` with import sorting, NumPy docstrings, full names (`cell_index`, not `cell_idx`), Polars frames named `frame`.

**Repo map**

| Path | Holds |
| --- | --- |
| `crates/cytoplex-error` | `CytoplexError`, generated from `errors.toml` (8.1) |
| `crates/cytoplex-store` | Zarr layout, tile I/O, importers |
| `crates/cytoplex-core` | Schema, expressions, name resolver, handles |
| `crates/cytoplex-plan` | Logical plan, optimizer, `explain`, `estimate` |
| `crates/cytoplex-exec` | Streaming CPU executor, SIMD kernels |
| `crates/cytoplex-algo` | QC, HVG, PCA, kNN, clustering, DE |
| `crates/cytoplex-gpu` | CubeCL kernels, cudarc bindings |
| `crates/cytoplex-py` | PyO3 bindings |
| `python/cytoplex` | Python package and `.pyi` stubs |

## 1. Workspace and tooling

Goal: a repo where `import cytoplex` works, CI is green on Linux, macOS and Windows, and an agent can learn the rules from one file.

Done (1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7): see [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md#1-workspace-and-tooling).

## 2. Storage (`cytoplex-store`)

Goal: a Zarr v3 store where reading a few genes costs about the same as reading a few cells.

Done (2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 2.10, 2.11): see [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md#2-storage-cytoplex-store).

- [ ] **2.12 Benchmarks of native `.h5ad` scans.** An `.h5ad` arm in the `benchmarks/scanpy_workflow` workflow, a run with a cold file cache and a 1M-cell file. 2.10 measured up to 200k cells with the file cached. (added Dec 14, 2026)
  - Depends: 2.10
  - Done when: time and peak memory of each are in `performance.md`, with the cases where `.cpx` wins.
- [ ] **2.13 Faster conversion of matrices stored by gene.** `convert` of a 50k-cell `csc_matrix` (71 million values, gzip) takes 9.4 s and 1,290 MB, and `scan` refuses such files (2.10), so this is the only way in for them. Profile it, write the strategy in `performance.md` and stop for the user's approval, as 12.4. (added Dec 14, 2026)
  - Depends: none
  - Done when: the cause is profiled, a target is agreed with the user and it is met; outputs bit-identical.
- [x] **2.14 `obsm` and `obsp` of `.h5ad` files.** `convert` and `scan` read the embeddings and graphs of an `.h5ad` alike (done Dec 23, 2026, issue 57; neither did before), so files from scanpy keep their PCA, UMAP and neighbour graphs. Set aside by the user, Dec 14, 2026 ("not now"), with remote `.h5ad` files and blosc. (added Dec 14, 2026)
  - Depends: 2.10
  - Done when: both give the same embeddings and graphs, equal to anndata's on the fixtures.

## 3. Data model (`cytoplex-core`)

Goal: every name and type is checked when the plan is built, before any data is read.

Done (3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9): see [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md#3-data-model-cytoplex-core).

## 4. Lazy plan and optimizer (`cytoplex-plan`)

Goal: chained methods build a DAG that the optimizer rewrites into the fewest passes over the data.

Done (4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7): see [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md#4-lazy-plan-and-optimizer-cytoplex-plan).

## 5. Streaming CPU executor (`cytoplex-exec`)

Goal: any plan runs within a memory limit, uses every core, and gives the same answer on 1 or 64 threads.

Done (5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 5.10, 5.11, 5.12, 5.13, 5.14, 5.15, 5.16, 5.17, 5.18, 5.19, 5.20, 5.21, 5.22, 5.23, 5.24): see [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md#5-streaming-cpu-executor-cytoplex-exec).

## 6. Algorithms (`cytoplex-algo`)

Goal: the standard scanpy workflow, streamed, with each step checked against scanpy on the 1.5 fixtures.

Done (6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9, 6.10, 6.11, 6.12, 6.13, 6.14, 6.16, 6.17, 6.18, 6.19, 6.20, 6.21, 6.22): see [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md#6-algorithms-cytoplex-algo).

### Best-practice features (from [feature-gaps.md](feature-gaps.md), added Dec 1, 2026)

The gaps rated 7 or more against the single-cell best practices book (feature-gaps.md, section 1), added at the user's request. Each streams where the method allows, is checked against its reference package, and records time and peak memory in `performance.md`. Origins: R packages are matched through their Python ports or fixtures exported from R.

- [x] **6.23 Analytic Pearson residuals.** `normalize_pearson_residuals(theta, clip)` as a lazy per-block map from gene and cell totals (two statistics passes), and `highly_variable_genes(flavor="pearson_residuals")`. Origin: scanpy `experimental.pp` (Python), sctransform's analytic form (R). Significance 7/10: the book's recommended normalization for UMI counts.
  - Depends: 6.2, 6.3
  - Done when: residuals and selected genes match `sc.experimental.pp` within stated tolerances on pbmc3k; the map streams with peak memory bounded by one block plus the per-gene and per-cell totals.
  - Parity: [test_pearson_residuals.py](tests/test_pearson_residuals.py), against scanpy; [tolerances](tests/parity/tolerances.toml).
- [ ] **6.24 Deviance gene selection.** `highly_variable_genes(flavor="deviance")`: binomial deviance per gene on counts, optional `batch_key`, one streamed pass. Origin: scry `devianceFeatureSelection` (R). Significance 7/10: the book's recommended feature selection.
  - Depends: 6.3
  - Done when: deviances and the selected genes match scry on a fixture exported from R, within stated tolerances.
  - Parity: the test is written with the task, against the reference package named above; its [tolerances](tests/parity/tolerances.toml) entry is added then.
- [x] **6.25 Ambient RNA removal.** Import the raw (unfiltered) 10x matrix as a second source, estimate the soup profile from empty droplets, and correct counts per cluster (the SoupX method). Origin: SoupX (R). Significance 7/10: ambient contamination skews markers and DE in droplet data.
  - Depends: 2.6, 6.8
  - Done when: the estimated contamination fraction and corrected counts match SoupX on a fixture exported from R, within stated tolerances; the soup sum and the correction both stream.
  - Parity: [test_ambient_rna.py](tests/test_ambient_rna.py), against pysoupx (a Python port of SoupX) and SoupX's formulas, and [test_r_references.py](tests/test_r_references.py), against stored results of SoupX in R, as [test_real_samples.py](tests/test_real_samples.py) with real empty droplets; [tolerances](tests/parity/tolerances.toml).
- [x] **6.26 Gene set and TF activity scores.** A per-cell scoring step for a weighted gene-set network (ULM first, then AUCell), taking the network as a Polars frame (CollecTRI, PROGENy or MSigDB supplied by the user, e.g. from decoupler), plus scanpy's `score_genes`. Origin: decoupler (Python and R), scanpy. Significance 7/10: pathway and transcription-factor activity per cell.
  - Depends: 6.2
  - Done when: ULM, AUCell and `score_genes` results match decoupler and scanpy on pbmc3k within stated tolerances; scoring streams with one block in memory.
  - Parity: [test_gene_scores.py](tests/test_gene_scores.py), against scanpy and decoupler, and [test_cell_cycle.py](tests/test_cell_cycle.py) (issue #83); [tolerances](tests/parity/tolerances.toml).
- [x] **6.27 CellTypist annotation.** Apply a CellTypist logistic-regression model (its saved weights) as a per-cell streamed score, with majority voting over clusters. Origin: CellTypist (Python). Significance 7/10: automated cell-type labels from a pretrained reference.
  - Depends: 6.2, 6.8
  - Done when: predicted labels and probabilities equal `celltypist.annotate` on pbmc3k with a published model, with and without majority voting.
  - Parity: [test_cell_types.py](tests/test_cell_types.py), against celltypist; [tolerances](tests/parity/tolerances.toml).

## 7. Python API (`cytoplex-py`, `python/cytoplex`)

Goal: a small, chainable surface where every method has one return type and a typed stub.

Done (7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9, 7.10, 7.11): see [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md#7-python-api-cytoplex-py-pythoncytoplex).

## 8. Agent-friendliness

Goal: an agent can inspect data, write a pipeline, check it and fix its own mistakes without reading the matrix or the source code.

Done (8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7): see [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md#8-agent-friendliness).

## 9. GPU backend (`cytoplex-gpu`)

Goal: the same plan runs on a GPU by changing `on(device=...)`, with results matching the CPU.

Done (9.1, 9.2, 9.5, 9.6, 9.8, 9.9, 9.10): see [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md#9-gpu-backend-cytoplex-gpu).

- [ ] **9.3 CUDA libraries.** cuSPARSE SpMM and cuBLAS GEMM through `cudarc` for PCA; pinned buffers and double-buffered host-to-device copies so reads overlap compute.
  - Depends: 9.1, 6.5, 5.12
  - Done when: GPU PCA matches CPU PCA within the 6.5 tolerances.
  - Note (Nov 27, 2026, from 9.8, done first on the maestro's reorder): `pca` already runs on CUDA through 9.8's CubeCL kernels (`cytoplex-gpu/src/kernels_matrix.rs`; `"pca"` is in `CUDA_KERNELS`), unverified here (no NVIDIA GPU). What is left: cuSPARSE SpMM and cuBLAS GEMM as CUDA's preferred path, by branching on `self.device == Device::Cuda` inside `DeviceKernels::sparse_dense` (`X D`) and `DeviceKernels::sparse_transposed_dense` (`X^T D`, continuing `PairSums`) in `launch_matrix.rs`; same arguments and results, so cytoplex-exec's `pca/gpu.rs` and the placement are unchanged (keep R11: a fixed reduction order, and a leaf split into parts must give the bits of the whole block, which is why the sums are carried as pairs); the pinned buffers and double-buffered copies; and running `gpu_matrix::` on a CUDA machine.
- [ ] **9.4 GPU neighbours.** Tiled brute-force distance via GEMM plus top-k selection.
  - Depends: 9.3, 6.6
  - Done when: results equal CPU exact mode.
  - Note (Nov 27, 2026, from 9.8): exact `neighbors` already runs on any GPU through 9.8's CubeCL tiled distances (squared Euclidean, or cosine from a dense GEMM `A B^T`) and top-k (`DeviceKernels::nearest_keys`), with a host check that makes the graph equal the CPU's exact search (`cytoplex-exec/src/neighbors_gpu.rs`: candidates re-ranked with the CPU's distances, a row searched again on the CPU when the `f32` keys cannot prove its neighbours). Verified on Metal; unverified on CUDA. What is left: a cuBLAS GEMM for the distances on CUDA (behind `nearest_keys`, same results), and the CUDA run of `gpu_matrix::`.
- [ ] **9.7 GPU CI.** GPU tests on a self-hosted runner; skipped with a visible notice elsewhere.
  - Depends: 1.4, 9.2
  - Done when: the GPU job runs on every PR that touches `cytoplex-gpu` or `cytoplex-exec`.
- [ ] **9.11 DLPack from device memory.** Since 9.5, `to_torch` and `__dlpack__` hand over host memory (`kDLCPU`): cytoplex's results are read back to the host, so `to_torch(device="cuda")` copies once, through PyTorch. Once a step keeps its output on the GPU (9.3, 12.2), export it as a `kDLCUDA` (or ROCm) DLPack tensor from `cytoplex-gpu`'s buffer, honouring the consumer's `stream`, so a CUDA tensor shares cytoplex's device pointer. Also decide whether `torch` joins the dev dependencies (today the torch tests of `tests/test_dlpack.py` skip without it; 9.5 ran them with `uv run --with torch`). (added Nov 22, 2026, by 9.5)
  - Depends: 9.3, 9.5
  - Done when: on a CUDA machine, a tensor from `to_torch(device="cuda")` of a GPU-computed embedding has the `data_ptr()` of cytoplex's device buffer (test, skipped visibly elsewhere).

## 10. Testing, benchmarks, docs, release

Goal: correctness and speed are measured on every PR, and 1.0 ships as wheels with a migration guide. 10.1–10.3 start with M1 and grow with each milestone.

Done (10.1, 10.2, 10.3, 10.4, 10.5, 10.7, 10.8): see [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md#10-testing-benchmarks-docs-release).

- [ ] **10.6 Release.** abi3 wheels via maturin, PyPI trusted publishing, semantic versioning, and a stated policy for reading older `format_version` stores.
  - Depends: 1.4, 10.5
  - Done when: `pip install cytoplex` works on Linux, macOS and Windows from a tagged release.
  - Built (Nov 27, 2026), everything up to the publish: the version is 0.1.0, from one source (`[workspace.package] version`), semantic versioning and what it covers stated in `docs/release.md`; `pyproject.toml` declares the runtime dependencies (NumPy, Polars, SciPy, which the extension imports and which no wheel declared before) and PyPI metadata, abi3 wheels (`abi3-py310`) stripped. `.github/workflows/release.yml`: a `v*` tag publishes to PyPI by trusted publishing (OIDC, environment `pypi`), a run by hand is the TestPyPI dry run (environment `testpypi`, or `-f repository=none`); it checks that the commit is on `main`, the tag matches the version, the `CHANGELOG.md` section is dated and the licence texts exist (`scripts/release_version.py`), calls `ci.yml` (now `workflow_call` instead of its own tag trigger) and publishes CI's six wheels plus an sdist once lint, tests and wheels pass. CI's wheel job now installs each wheel on Python 3.10 (3.13 on Windows ARM64) and runs `scripts/wheel_smoke.py` (convert, QC, normalize, HVG, PCA, neighbours, Leiden). Store read policy in `docs/release.md` ("Reading older stores", linked from `format.md` §11): before 1.0 a release reads exactly the format versions it lists and refuses older and newer ones with `CP-E115`; from 1.0, 1.y reads every 1.x and refuses other majors; never in place. `tests/test_release.py` holds the version check, the refusal of older (`0.0`) and newer stores, the docs table against `SUPPORTED_FORMAT_VERSIONS`, and the workflow's publish rules. `CHANGELOG.md` has the 0.1.0 entries under `[Unreleased]`. macOS arm64 is the first-class wheel (the Mac proof of concept, Nov 27, 2026): checked by hand before each release; the Linux and Windows wheels are built and smoke-tested by CI only. Checked locally: the macOS arm64 abi3 wheel built with `maturin build --release`, installed in a fresh Python 3.10 venv, passes the smoke test and the pbmc3k pipeline (2,638 cells after QC).
  - Left for the user (the release checklist in `docs/release.md` has the commands):
    1. Create the PyPI and TestPyPI trusted publishers (project `cytoplex`, workflow `release.yml`, environments `pypi` and `testpypi`) and the two GitHub environments (a required reviewer on `pypi`).
    2. Add the licence files: `pyproject.toml` says `MIT OR Apache-2.0`, but the repo has no `LICENSE-MIT`/`LICENSE-APACHE` (they need the copyright holder's name), so the wheels would carry no licence text; the release check refuses until they exist (then set `license-files` in `pyproject.toml`).
    3. Date the changelog (`## [0.1.0] - YYYY-MM-DD`), run the TestPyPI dry run (`gh workflow run release.yml --ref main`) and install from TestPyPI. It is also the first run of the manylinux, Windows ARM64 and macOS x86_64 wheel builds with the bundled HDF5 (memory/hdf5_static_build.md).
    4. Push the first tag (`v0.1.0`) and approve the `pypi` environment.
    5. Check `pip install cytoplex` on Linux, macOS and Windows; then tick 10.6.

## 11. Milestones

A milestone closes when every task in it is ticked and the exit check in its box passes.

&#91;embedded content: milestone order · 6 milestones, exit check in each box\]

M4 can start 9.1 and 9.2 right after M2, but 9.3 and 9.4 wait for CPU PCA and neighbours (6.5, 6.6), shown by the dashed arrow.

| Milestone | Tasks |
| --- | --- |
| M0 Skeleton | 1.1–1.6, 8.1 |
| M1 Read and inspect | 2.1–2.6, 3.1–3.9, 4.1–4.7, 5.1–5.2, 7.1, 7.3–7.5, 7.7, 8.2–8.3 |
| M2 CPU pipeline | 5.3–5.7, 6.1–6.3, 7.2, 7.6, 10.1–10.3 |
| M3 Full analysis | 2.9, 5.12–5.15, 6.4–6.10, 6.12, 6.16–6.17, 7.8, 8.4–8.7, 10.7 |
| M4 GPU backend | 9.1–9.2, 9.5–9.6, 9.8–9.10 |
| M5 1.0 release | 2.7–2.8, 6.11, 10.5–10.6 |
| M6 Optimization | 12.1, 12.4–12.14 (one task per slow step, and follow-ups), and the speed tasks they absorb: 5.22–5.24, 6.15, 6.18, 10.4 |
| M7 Best-practice features | 6.20–6.27 (from feature-gaps.md, added Dec 1, 2026) |
| Later: other platforms | 9.3, 9.4, 9.7, 9.11 (NVIDIA and GPU CI) |

M6 starts only when M3 to M5 are done (decided by the user, Nov 21, 2026: "premature optimization is a curse"). Since the Mac proof of concept is the aim (Nov 27, 2026), the NVIDIA-only and GPU CI tasks moved to "Later: other platforms" and do not hold M6 back, and neither does 10.6's publish to PyPI, which waits for the user. Until then tasks build features and correctness; a task that touches a hot path still records its time and peak memory in `performance.md` (AGENTS.md), but nobody chases speed. Speed tasks found earlier (5.22–5.24, 6.15, 6.18, 10.4) wait for M6 and feed 12.1.

## 12. Optimization (`M6`, after the feature milestones)

Goal: every performance-critical step is profiled, benchmarked against scanpy, and made faster by a written, approved strategy, with no loss of accuracy. The target machine is an Apple Silicon Mac, and the aim is to beat scanpy there in time and in peak memory, preferably many times over (section 0, Nov 27, 2026); other platforms are measured later.

Done (12.1, 12.2, 12.3, 12.4, 12.5, 12.6, 12.7, 12.8, 12.9, 12.10, 12.11, 12.12): see [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md#12-optimization-m6-after-the-feature-milestones).

Accuracy rule for all of 12: a change that keeps the algorithm gives bit-identical output (R11) at every thread count; a change that alters the algorithm (an approximation, a different solver, lower precision) stays inside the 10.2 tolerance table without loosening any entry, keeps the cluster labels (ARI against the unoptimized run reported), and is recorded in `deviations.md`. A speed-up that fails this is not taken.

Tasks 12.4–12.10 are the ranked list from 12.1's first pass (`performance.md`). Each one runs in its own session, alone on the machine, and does three things in order: profile its step with `samply` and name the hotspots; write the strategy in `performance.md` (cause, options, expected gain, accuracy risk under the rule above) and stop for the user's approval of it and of a stop condition; then implement, re-measure on the 12.1 benchmark (50k at 1, 4 and 10 threads, and 1M where the step runs there) and record before and after. Numbers below are cytoplex / scanpy at 50k cells, 10 threads, from Nov 27, 2026. (added Nov 28, 2026, at the user's request)

- [ ] **12.13 PCA's held input resident on Metal (possible later task, not scheduled).** 12.7's option C (`performance.md`, "The Metal paths (task 12.7)"): upload PCA's held CSR and its CSC once per run instead of per fold and pass, one launch per leaf, sums kept on the device, tiled kernels. Today each fold builds a host CSC copy and uploads it (at 50k: 65 ms build, 32 ms upload, 34 ms kernel, against about 16 ms for the CPU's whole product). Expected: a clear win on one thread only (2.9 s to perhaps 1.2 s), about even on 10; since `auto` cannot depend on the thread count (R11), it would serve only `device="metal"`. Costs a device copy of the held input on unified memory, about +200 to 400 MB peak RSS at 50k and +1 to 1.5 GB at 200k, against the memory goal. (added Nov 30, 2026, from 12.7; the maestro: "C stays out; note it in the plan as a possible later task")
  - Depends: 12.7, 12.10 (the store read and CPU preprocessing it shares)
  - Done when: as 12.4, with `auto` re-measured against the CPU at 50k (1, 4, 10 threads) and 200k (10 threads), and the PCA parity tolerances unchanged.
- [ ] **12.14 Gene selections reach the store read.** The executor reads every gene block of a layer (`block_stream.rs` passes `AxisSelection::All` to the tile reader), and projection pushdown keeps members (layers, columns), not genes. So `pull_genes`, `pull(gene_expression(...))` and `select_genes` followed by a terminal decode the whole layer: one gene at 50k takes about 0.6 s on 1 thread, as long as a full pass, where the tile reader with the selection pushed in takes 0.035 s. Push a `select_genes` (and the genes a gene-expression pull reads) into the scan's read as an `AxisSelection` of genes, keeping blocks, bits and `explain()` honest (the scan line shows the genes read). Then re-run 10.4's lookup measurements through the Python API and decide `G`: in 10.4's study `G = 512` read lookups 0.5x to 0.7x as long and made full passes and `rank_genes_groups` 6 to 15% slower (`performance.md`, "Tile size study"). (added Dec 1, 2026, from 10.4; approved by the user with 10.4's proposal)
  - Landed with issue 35 (Dec 19, 2026): a run that reads genes of a stored layer (cell steps on genes, `select_genes`) reads only their gene blocks, each gene keeping its column (`operator.rs::read_genes`). Left: layers computed in the plan (a map checks every value, and `normalize_total` needs the cell totals), `explain()` and `estimate()` (they still count the whole layer), and `G`.
  - Depends: 10.4
  - Done when: `pull_genes` of 1 and 20 genes at 50k reads only their gene blocks (counted tile reads, as `tile_reader.rs`'s tests count them) and is within 1.2x of the tile reader's own lookup; outputs bit-identical at 1, 4 and 10 threads; `G` decided from the re-run, recorded in `docs/format.md` §4.1 and `performance.md`.
- [ ] **12.15 An opt-in Adam UMAP layout, as umap-learn 0.6's.** umap-learn 0.6.0 (Nov 10, 2026) keeps its 0.5 layout as the default (`compatibility_layout=True`, bit-identical to 0.5.12, checked) and adds `optimizer="adam"`: each cell sums its edge and negative-sample forces into its own buffer, then moves once per block of 4,096 cells, in parallel over the cells of a block; negative targets are fixed by the edge index and epoch (no generator) inside a window of a random-projection order; repulsion is capped by `tanh`; the learning rate follows its own warm-up schedule. scanpy 1.13 keeps the 0.5 layout under its default preset and uses the new one under `ScanpyV2Preview`. This is 12.6's option E, then not proposed for want of a reference; 0.6 is that reference. Add it as an opt-in `optimizer` argument of `umap` (default: today's exact layout, unchanged), with cytoplex's spectral start. Measured at 50k (scratch run, Dec 2, 2026, 200 epochs, medians of 3 interleaved rounds under the bench lock): umap-learn 0.5.12 14.56 s; 0.6.0 Adam, spectral start, 10 threads 2.31 s (13.7 s CPU, 342 MB); 0.6.0 Adam, 1 thread 10.03 s; Adam's layout has the same bits on 1 and 10 threads; trustworthiness (15 neighbours, 5 × 5,000-cell subsets) 0.9502 against 0.9495. cytoplex today: 6.77 / 3.99 s on 1 / 10 threads (12.12). (added Dec 2, 2026, at the user's request)
  - Depends: 12.12
  - Done when: as 12.4 (profile, written strategy, the user's approval and stop condition); the dev environment's umap-learn is 0.6 (the default layout's parity unchanged, since 0.6's default is 0.5.12 bit for bit); the Adam layout's trustworthiness on the parity fixtures and the 50k data is inside umap-learn 0.6 Adam's range over seeds 0 to 4, with a `tests/parity/tolerances.toml` entry; bit-identical at 1, 4 and 10 threads and on every platform (R11); faster than the exact layout on 10 threads at 50k and 200k; `deviations.md` gains a row for the Adam layout.
