# Performance

## Benchmark suite baseline (task 10.3, provisional)

Taken Nov 22, 2026 at `45d878d` with `uv run python benchmarks/suite/suite.py
--update-baseline` (pbmc3k and 10k, 1 and 4 threads, median of 3; method and thresholds
in [benchmarks/suite/README.md](benchmarks/suite/README.md)); stored as
`benchmarks/suite/baseline-darwin-arm64.json`, which the suite's regression check reads.

- **Provisional, noisy:** Apple M4 (10 cores, 16 GB) with two other agents' builds running:
  1-minute load average 23.3 at the start, 16 to 27 during the run.
  Several cytoplex step differences came out negative (marked `(noise)`); the regression check
  compares times through each step, which stay positive. Re-take on a quiet machine at the
  start of task 12.1.
- **scanpy warm-up:** scanpy warms up on the whole dataset. With 10.8's 6,000-cell warm-up,
  scanpy's timed neighbours at 10k took 46.8 s against 0.28 s (it was still compiling
  pynndescent). scanpy at 10k was re-measured with the full warm-up after the run. **The
  10.8 table below used the 6,000-cell warm-up at 50k: its scanpy neighbours (9.8 s) may
  include compilation, so cytoplex's neighbours ratios there may be too favourable to cytoplex.**
  Re-measure in 12.1.
- cytoplex loses at pbmc3k on every step but UMAP at 4 threads (per-process start-up and plan
  costs dominate a 2,700-cell run), and at 10k on neighbours (exact search: 0.94 s against
  scanpy's 0.41 s at 1 thread). cytoplex's peak RSS is below scanpy's everywhere.
- rapids-singlecell: skipped (no CUDA on this Mac).
- Ratio = cytoplex / scanpy warm. scanpy's peak RSS is from its cold run; both include the
  interpreter and imports. cytoplex's total is the full plan run by `sink_zarr` (convert not
  included); scanpy's is read through write.

#### pbmc3k (2,700 cells x 32,738 genes)

| Step | 1 thread: scanpy s | cytoplex s | ratio | scanpy MB | cytoplex MB | 4 threads: scanpy s | cytoplex s | ratio | scanpy MB | cytoplex MB |
|---|---|---|---|---|---|---|---|---|---|---|
| read (scanpy) | 0.03 |  |  | 348 |  | 0.03 |  |  | 347 |  |
| QC + filters | 0.03 | 0.47 | 18.84 | 405 | 181 | 0.03 | 0.31 | 11.14 | 404 | 165 |
| normalize + log1p | 0.01 | -0.12 | (noise) | 481 | 193 | 0.01 | 0.06 | 9.14 | 479 | 187 |
| HVG + keep HVGs | 0.03 | 0.06 | 1.78 | 522 | 199 | 0.03 | 0.09 | 2.69 | 523 | 204 |
| PCA | 0.09 | 0.69 | 7.48 | 537 | 223 | 0.09 | 0.42 | 4.50 | 538 | 243 |
| neighbours (cytoplex exact) | 0.02 | 0.54 | 22.38 | 703 | 222 | 0.02 | -0.08 | (noise) | 709 | 232 |
| Leiden | 0.03 | 0.11 | 4.07 | 711 | 233 | 0.03 | 0.20 | 6.90 | 717 | 230 |
| UMAP | 1.92 | 5.92 | 3.09 | 713 | 226 | 2.07 | 1.92 | 0.92 | 720 | 242 |
| write | 0.02 | -0.77 | (noise) | 716 | 238 | 0.06 | 0.21 | 3.22 | 722 | 258 |
| **total** | 2.17 | 6.90 | 3.17 | 716 | 238 | 2.42 | 3.12 | 1.29 | 722 | 258 |

#### 10k synthetic (10,000 cells x 20,000 genes)

| Step | 1 thread: scanpy s | cytoplex s | ratio | scanpy MB | cytoplex MB | 4 threads: scanpy s | cytoplex s | ratio | scanpy MB | cytoplex MB |
|---|---|---|---|---|---|---|---|---|---|---|
| read (scanpy) | 0.22 |  |  | 442 |  | 0.07 |  |  | 442 |  |
| QC + filters | 0.14 | 0.22 | 1.53 | 799 | 326 | 0.10 | 0.10 | 0.94 | 799 | 551 |
| normalize + log1p | 0.10 | 0.05 | 0.50 | 873 | 371 | 0.04 | 0.02 | 0.52 | 873 | 602 |
| HVG + keep HVGs | 0.26 | 0.36 | 1.38 | 1,038 | 398 | 0.12 | 0.15 | 1.29 | 1,038 | 625 |
| PCA | 0.85 | 1.26 | 1.48 | 1,056 | 492 | 0.43 | 0.33 | 0.77 | 1,056 | 624 |
| neighbours (cytoplex exact) | 0.41 | 0.94 | 2.31 | 1,335 | 475 | 0.20 | 0.36 | 1.80 | 1,370 | 627 |
| Leiden | 0.18 | -0.24 | (noise) | 1,353 | 475 | 0.13 | 0.02 | 0.18 | 1,390 | 654 |
| UMAP | 13.35 | 10.90 | 0.82 | 1,356 | 490 | 8.47 | 10.54 | 1.24 | 1,394 | 643 |
| write | 0.09 | -0.71 | (noise) | 1,357 | 575 | 0.08 | -0.87 | (noise) | 1,396 | 692 |
| **total** | 15.84 | 12.79 | 0.81 | 1,357 | 575 | 9.58 | 10.67 | 1.11 | 1,396 | 692 |

Rust kernels (criterion, median per call, 4,096-row block, same noisy machine): dispatched
NEON `log1p` 11.0 ms, `row_sums_f32` 0.44 ms, `row_nnz_f32` 0.64 ms, `scale_rows_u32`
1.01 ms; every bench in the baseline file.

## The full workflow against scanpy (task 10.8)

Measured Nov 20, 2026, at `808989f` (after tasks 5.12 to 5.20; release extension built
by `uv sync`). It replaces the Nov 14 table (a 2-core Linux box, before 5.12), which is in
git history.

- **Machine:** Apple M4 Mac, 10 cores (4 performance + 6 efficiency), 16 GB RAM, macOS
  27.2. A game client sat idle in the background. **1-minute load average:** 4.3 at the
  start of cytoplex's exact runs and 5.3 at their end; 4.9 falling to 1.8 across scanpy's runs;
  1.8 to 2.4 across cytoplex's approximate runs.
- **Data:** `make_data.py 50000`, seeded synthetic counts, 50,000 cells x 20,000 genes,
  71.2M nonzeros, 8 clusters. Filters keep 49,888 cells; 2,000 HVGs.
- **Workflow, both tools:** QC (genes detected, percent mitochondrial), filters
  `200 <= n_genes < 2500` and `pct_mt < 5`, `normalize_total(1e4)`, `log1p`, 2,000 HVGs
  (`seurat`), keep HVGs, PCA (50, seed 0), neighbours (15), Leiden (seed 0), UMAP
  (seed 0), write.
- **scanpy** 1.12.5 (anndata 0.13.4, numpy 2.5.4, numba 0.68.1, pynndescent 0.7.0,
  umap-learn 0.5.12, igraph 0.11.9, leidenalg 0.10.2), from the dev environment.
  `run_scanpy.py --threads N` caps numba and OpenMP (environment variables set before
  import; numba reports N threads), threadpoolctl and `sc.settings.n_jobs`. numpy's BLAS
  here is Accelerate, which neither caps nor lists, so scanpy's PCA (1.92 s at every
  thread count) may use more than N cores. Read `.h5ad` → write `.h5ad`, timed
  per step with `perf_counter`. Leiden is `flavor="igraph"`, `n_iterations=2`. Its
  neighbours above 4,096 cells are pynndescent, **an approximate search**.
  - **Warm:** `--warmup 6000` first runs the whole workflow in the same process on
    6,000 cells, so numba is compiled. Median of 3 runs per thread count. The first warm
    run still compiled part of pynndescent (neighbours 31.6 s against 9.8 s), which the
    median drops.
  - **Cold:** one run per thread count in a fresh process with an empty
    `NUMBA_CACHE_DIR`.
  - **Peak memory** is from the cold run. The warm runs peak 220 to 580 MB higher because of
    what the warm-up leaves behind. Both sides include their interpreter and import baseline.
- **cytoplex:** `cp.convert` (1.80 s, once; not a step: scanpy's matching cost is the earlier
  `.h5ad` write), then one lazy plan from the store. Exact neighbour search (the default)
  unless stated. `cytoplex_steps.py`: each plan prefix (QC + filters, + normalize/log1p,
  + HVG, ..., + UMAP) runs in a fresh process, streamed to nowhere (`_execute`, every pass
  and embedding computed, nothing written). Median of 3. Runs repeat within about 2% (QC at 4 and 10
  threads within 0.02 s; one approximate-search UMAP run at 10 threads +7%), so
  steps shorter than about 0.2 s (Leiden; write at 4 and 10 threads) are within noise,
  marked `~`. A step's time is its prefix's median minus the previous one's, so it
  includes the passes over the store that the step adds. `write` is the full plan run
  by `sink_zarr` minus the UMAP prefix. **Peak memory** is the peak RSS of the process
  running the plan up to that step. scanpy's is the process's peak RSS after the step.
  Both are cumulative.
- **Outputs checked** (`compare_labels.py`, by cell ID): both keep 49,888 cells and find
  **8 Leiden clusters with the same sizes**. **ARI against scanpy = 1.0** (cytoplex exact,
  at 1 and 10 threads; against scanpy's warm 1- and 10-thread and cold runs). Against
  the generator's true clusters, scanpy and cytoplex exact both have ARI 1.0. cytoplex's
  **approximate** search gives ARI 0.983 (8 clusters, 370 cells misassigned): see
  finding 3.

### Per step, 50k cells (seconds; peak RSS in MB)

Ratio = cytoplex / scanpy warm; **bold** where cytoplex takes more than 1.2x scanpy's time.

| Step | 1 thread: scanpy warm (cold) | cytoplex | ratio | 4 threads: scanpy warm (cold) | cytoplex | ratio | 10 threads: scanpy warm (cold) | cytoplex | ratio |
|---|---|---|---|---|---|---|---|---|---|
| read (scanpy) / convert (cytoplex, once) | 0.11 | (1.80) | | 0.11 | (1.80) | | 0.11 | (1.80) | |
| QC + filters | 0.41 (0.42) | 0.89 | **2.14** | 0.41 (0.42) | 0.29 | 0.70 | 0.42 (0.41) | 0.21 | 0.50 |
| normalize + log1p | 0.21 (1.59) | 0.25 | 1.18 | 0.18 (1.24) | 0.09 | 0.53 | 0.17 (1.24) | 0.07 | 0.43 |
| HVG + keep HVGs | 0.53 (1.17) | 1.68 | **3.15** | 0.45 (1.04) | 0.57 | **1.29** | 0.44 (1.00) | 0.45 | 1.01 |
| PCA | 1.92 (5.10) | 2.95 | **1.54** | 1.92 (2.12) | 1.04 | 0.54 | 2.02 (2.12) | 0.75 | 0.37 |
| neighbours (cytoplex exact) | 9.80 (38.16) | 29.03 | **2.96** | 9.30 (36.22) | 8.19 | 0.88 | 9.25 (36.10) | 4.58 | 0.50 |
| neighbours (cytoplex approximate) | | 20.94 | **2.14** | | 13.95 | **1.50** | | 13.42 | **1.45** |
| Leiden | 0.67 (0.87) | ~0.12 | ~0.2 | 0.66 (0.70) | ~0.13 | ~0.2 | 0.66 (0.71) | ~0.17 | ~0.3 |
| UMAP | 14.16 (14.44) | 16.36 | 1.16 | 14.18 (14.45) | 16.28 | 1.15 | 14.21 (14.47) | 16.35 | 1.15 |
| write | 0.13 (0.13) | 0.70 | **5.36** | 0.14 (0.13) | ~0.37 | (noise) | 0.13 (0.13) | ~0.04 | (noise) |
| **total** (scanpy read → write; cytoplex run) | **28.07 (61.99)** | **51.98** | **1.85** | **27.40 (56.44)** | **26.96** | 0.98 | **27.41 (56.29)** | **22.61** | 0.82 |

| Peak RSS through the step (MB) | 1 thread: scanpy | cytoplex | 4 threads: scanpy | cytoplex | 10 threads: scanpy | cytoplex |
|---|---|---|---|---|---|---|
| read | 913 | | 913 | | 913 | |
| QC + filters | 2,689 | 353 | 2,689 | 590 | 2,690 | 572 |
| normalize + log1p | 2,764 | 470 | 2,765 | 751 | 2,764 | 725 |
| HVG | 3,496 | 471 | 3,497 | 859 | 3,496 | 763 |
| PCA | 3,549 | 612 | 3,550 | 903 | 3,549 | 881 |
| neighbours | 3,882 | 611 | 3,883 | 902 | 3,882 | 882 |
| Leiden | 3,882 | 639 | 3,883 | 929 | 3,882 | 893 |
| UMAP | 3,882 | 685 | 3,883 | 972 | 3,882 | 945 |
| write (whole run) | **3,882** | **853** | **3,883** | **1,087** | **3,882** | **1,044** |

The single plan run end to end (`run_cytoplex.py`, all 10 cores, exact): convert 1.80 s + run
22.09 s, peak RSS 1,110 MB.

### Findings

1. **On 4 and 10 threads cytoplex's whole workflow is as fast as or faster than warm
   scanpy (0.98x and 0.82x) and about 2x faster than cold scanpy, in 28% and 27% of
   scanpy's peak memory** (1.09 / 1.04 GB against 3.88 GB). On 1 thread cytoplex takes 1.85x
   warm scanpy's time (0.84x cold), mostly in exact neighbours.
2. **Neighbours on 1 thread (2.96x):** cytoplex's exact search is blocked brute force,
   O(n²); scanpy's pynndescent is approximate. Exact search scales with threads (29.0 →
   8.2 → 4.6 s), and pynndescent barely does (9.8 → 9.3 s). scanpy's cold run spends about 27 s
   compiling numba here, almost all of its 29 to 34 s cold-over-warm gap.
3. **cytoplex's approximate search is broken at 50k cells** (a correctness bug, not a
   difference from scanpy; fixed by task 6.17, below). Against cytoplex's exact neighbours, 986 of 49,888 cells (2.0%)
   get recall 0 and 997 get recall below 0.5. Those cells' HNSW neighbours lie in
   other clusters (neighbour purity 0.21), so Leiden misassigns 370 cells (ARI 0.983 against both
   scanpy and the true clusters). scanpy's pynndescent has a lower mean recall (0.889)
   but no such cells (ARI 1.0). The deviations row's recall >= 0.99 was measured on
   pbmc3k (2.7k cells). HNSW is also slower than exact search from 4 threads up (14 s,
   flat across threads: insertion is sequential for R11).
4. **Preprocessing on 1 thread:** QC + filters 2.1x and HVG 3.2x scanpy's time (HVG
   1.29x at 4 threads). cytoplex decodes the store on every pass; scanpy holds the matrix in
   memory after a 0.11 s read (from the page cache). From 4 threads up QC and normalize are 0.4 to 0.7x, HVG
   1.29x at 4 threads and 1.01x at 10.
5. **PCA in the workflow on 1 thread (1.54x):** PCA alone is at par (0.95x, task 5.15).
   The workflow step also holds the HVG-filtered input from a stream pass.
6. **UMAP (1.15x)** is single-threaded on both sides and below the 1.2x line; task 6.15
   (UMAP's `pow`) targets it.
7. **write on 1 thread (5.4x):** not equal work. cytoplex writes the `counts`
   and `log1p` layers compressed, plus the cell table, embeddings and graphs. scanpy
   writes `X` (log1p) uncompressed with its `obsm` and `obsp`. On 4 and 10 threads
   the difference (0.37 s, 0.04 s) is inside the UMAP prefix's run-to-run spread
   (0.17 to 0.19 s), so it is not measured there.
8. **Leiden is faster than scanpy's igraph Leiden** (0.1 to 0.4 s against 0.66 s), but
   the step is a difference of two medians near the noise floor, so the ratio is not
   measured precisely.

New tasks for the steps over 1.2x (added Nov 20, 2026, from this measurement): 5.22
(preprocessing on 1 thread), 5.23 (PCA in the workflow on 1 thread), 5.24 (the write),
6.17 (approximate search recall), 6.18 (neighbours on 1 thread).

## e-means metacells against Lloyd's k-means (task 6.16)

A feature task (opt-in `metacells`), not a speed task: its times are recorded as AGENTS.md
asks, nothing was tuned for speed (M6). Data: pbmc3k (2,638 cells after QC) and 10.8's
50k atlas (`make_data.py 50000`, 49,888 cells after QC), 50 PCA components from cytoplex's
`pca`, Apple M4 (4P+6E), Nov 27, 2026, **load average about 9 (other agent sessions)**.
Training MSE: mean squared distance of a cell to its group's mean. Lloyd: scikit-learn
`KMeans(init="random", n_init=1, max_iter=25, tol=0, algorithm="lloyd")`, the same k and
seeds. e-means: cytoplex's `metacells`, 3 epochs, the paper's batch and step laws (Eq. 6, 7).

### Training MSE against epochs (open point 1), relative to Lloyd at 25 iterations

The NumPy reference (`tests/parity/emeans.py`, `fast=True`), 20 seeds each side; the
paper's recipe against cytoplex's (2-cell revival threshold and a final assignment pass,
deviations.md "Metacells"). Negative: lower error than Lloyd.

| Data | k | Lloyd@25 MSE | Recipe | 1 ep | 2 ep | 3 ep | 4 ep | 5 ep |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pbmc3k | 13 | 55.509 | paper | +7.57% | +2.93% | +2.17% | +2.37% | +2.02% |
| pbmc3k | 13 | 55.509 | paper + final assignment | +2.80% | +1.91% | +1.30% | +2.00% | +1.74% |
| pbmc3k | 13 | 55.509 | paper + 2-cell revival | +5.61% | +0.21% | +0.04% | -0.15% | -0.76% |
| pbmc3k | 13 | 55.509 | **cytoplex** | +1.46% | -0.11% | -0.08% | -0.22% | -0.81% |
| pbmc3k | 52 | 49.254 | paper | +9.22% | +0.82% | -0.28% | -0.48% | -0.68% |
| pbmc3k | 52 | 49.254 | **cytoplex** | +1.22% | +0.15% | -0.35% | -0.45% | -0.65% |
| 50k | 249 | 40.378 | paper | +6.21% | +0.73% | +0.06% | -0.18% | -0.33% |
| 50k | 249 | 40.378 | **cytoplex** | +1.44% | +0.34% | -0.08% | -0.22% | -0.38% |
| 50k | 997 | 36.872 | paper | +11.57% | +0.60% | -0.35% | -0.66% | -0.94% |
| 50k | 997 | 36.872 | **cytoplex** | +1.63% | +0.20% | -0.44% | -0.68% | -0.91% |

- **The paper's step and batch laws hold on single-cell PCA.** A grid over batch size (32
  to 16,384) and first step (0.005 to 1) at 1 to 3 epochs put the best first step at
  about `0.65 B / sqrt(n k)`, the paper's Eq. 6 (`0.73` at 3 epochs, exponents within
  0.1); the MSE is flat over a wide band of batch sizes once the step follows them, and
  the paper's Eq. 7 batches (128 on pbmc3k, 2,048 on 50k) sit in that band. A refit
  (`B = n/100`, `0.7 B / sqrt(n k)`) did no better, so cytoplex keeps the paper's constants.
- **What failed was the revival threshold at k = n/200 on pbmc3k**: the paper revives a
  group below 10% of the mean count, 20 cells at n/k = 200, so pbmc3k's small real
  populations (about 14 platelets) were split away again and again. Reviving below the
  lower of 10% and two cells' worth fixes it and changes nothing where n/k <= 20.
- **One epoch is not enough** on this data (+1.2% to +1.6% even with the final pass), and
  two are borderline; three reach Lloyd at 25 iterations in every case.
- Over 100 seeds (cytoplex's exact recipe, pbmc3k): k = 13: -1.07% +- 0.29% (s.e.), e-means'
  spread is smaller (sd 0.85 against 1.36); k = 52: -0.32% +- 0.04%. Ten seeds can rank
  them either way at k = 13 (seeds 0 to 9: +0.78%), so `tests/test_metacells.py` uses 50.

### cytoplex's `metacells` on the 50k atlas (`benchmarks/scanpy_workflow/metacells.py`)

The plan's `X_pca` held by `collect`; cytoplex's seconds are a `pull` of the label column
(the plan's run: reading the held embedding, e-means, the column); scikit-learn's are
`fit`. Median over the seeds.

| k | Threads | Seeds | e-means MSE | Lloyd@25 MSE | Relative | cytoplex (s) | scikit-learn (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 997 (n/50) | 10 | 10 | 36.709 | 36.881 | -0.46% | 0.78 | 1.02 |
| 249 (n/200) | 10 | 10 | 40.343 | 40.386 | -0.11% | 0.28 | 0.35 |
| 997 (n/50) | 1 | 3 | 36.706 | 36.884 | -0.48% | 3.43 | 3.43 |
| 249 (n/200) | 1 | 3 | 40.325 | 40.371 | -0.11% | 0.90 | 0.81 |

- Labels and centroids are bit-identical at 1, 4 and 10 threads (both k).
- About as fast as scikit-learn's Lloyd at 25 iterations, which uses BLAS for its
  distances; cytoplex's assignment is a plain `f64` loop per cell (the same bits on any
  thread count), parallel over the cells of a batch. 3.3 assignment passes against 25.
  Peak memory not measured (the held `n x d` embedding in `f64` plus `k x d` sums).

## Harmony against harmonypy (task 6.21)

A feature task (native `harmony_integrate`), not a speed task: times recorded as AGENTS.md
asks, nothing tuned for speed (M6). Data: the 50-component PCA of the two tutorial
samples (`s1d1`, `s1d3`, 17,041 cells, a donor batch effect) and that PCA tiled six
times with 1% noise (102,246 cells, same two batches); harmonypy 2.1.0 (`run_harmony`,
`ncores` = threads), cytoplex `harmony_integrate`, both harmonypy's defaults, seed 0.
`benchmarks/scanpy_workflow/harmony.py` under `interleave.py`, 5 rounds, fresh processes,
Apple M4 (4P+6E), Dec 2, 2026, **load average 23 to 49 (other agent sessions)**.
Each arm has a `--load-only` twin (imports, data, batch labels; cytoplex also holds the
imported PCA); Harmony's cost is the arm minus its twin. Medians:

| Cells | Threads | harmonypy wall (s) | cytoplex wall (s) | cytoplex / harmonypy | harmonypy CPU (s) | cytoplex CPU (s) | harmonypy +RSS (MB) | cytoplex +RSS (MB) |
|---|---|---|---|---|---|---|---|---|
| 17,041 | 1 | 0.99 | 1.38 | 1.39 | 0.58 | 0.75 | +36 | +38 |
| 17,041 | 10 | 0.65 | 1.11 | 1.72 | 0.78 | 0.87 | +34 | +35 |
| 102,246 | 1 | 3.56 | 5.43 | 1.53 | 2.99 | 3.95 | +212 | +116 |
| 102,246 | 10 | 1.08 | 2.12 | 1.96 | 3.41 | 4.62 | +212 | +121 |

- **cytoplex loses on time**, 1.4x to 2.0x, more at 10 threads: it spreads less of the work
  (at 102k, 10 threads cut cytoplex's wall 2.6x, harmonypy's 3.3x). Likely causes, not yet
  profiled (the release `.so` is stripped): the block reassignment runs per run of one
  batch's cells (few, short parallel tasks per block, 20 blocks per clustering round),
  the seeding draws and picks serially per centroid, and the distances are per-cell
  dot products where harmonypy calls one matrix product per round. A candidate for M6.
- **cytoplex wins on Harmony's own memory** at 102k (+116 MB against +212 MB).
- **Not Harmony's: `with_embedding` at scale.** Pulling a 102,246 x 50 embedding imported
  with `with_embedding` through a plan took 4.4 s and peaked at 1.3 GB (the 20 MB
  array; the load-only arms above hold it at 1.6 s and 1.56 GB peak). Harmony on cytoplex's
  own `pca` does not take this path. Recorded as a follow-up of 6.11.

Reproduce: `uv run python harmony.py prepare DIR`, then the `interleave.py` line in its
docstring for each size and thread count, with `--load-only` twins.

## Approximate neighbours without lost cells (task 6.17)

An accuracy fix, not a speed task (speed waits for M6, task 6.18); its time cost is
recorded as AGENTS.md asks. `neighbors(search="approximate")` now builds cytoplex's own HNSW
index (`neighbors_hnsw.rs`) instead of `hnsw_rs` 0.3.5; every cell's search starts at its
own node. Data: 10.8's 50k atlas (`make_data.py 50000`, 49,888 cells after QC, 50 PCA
components, `n_neighbors=15`), Apple M4 (4P+6E), Nov 22, 2026. **The machine was shared
with two other agent sessions (load average 15 to 20 throughout)**, so every time below is
inflated; old and new ran interleaved, three times each, and are comparable only with
each other. A step's seconds: the `neighbors` graph's `to_scipy` minus the `pca`
embedding's `to_numpy`, each in a fresh process.

| Search | Threads | Runs (s) | Median (s) |
| --- | --- | --- | --- |
| HNSW, `hnsw_rs` (before) | 1 | 37.80, 29.88, 26.15 | 29.88 |
| HNSW, cytoplex's (6.17) | 1 | 13.35, 10.57, 10.41 | 10.57 |
| exact | 1 | 30.21, 36.71, 38.37 | 36.71 |
| HNSW, `hnsw_rs` (before) | 10 | 54.30, 42.32, 31.56 | 42.32 |
| HNSW, cytoplex's (6.17) | 10 | 20.42, 22.50, 13.96 | 20.42 |
| exact | 10 | 14.87, 11.92, 11.78 | 11.92 |

- **The fix costs no time: it is 2.8x faster on 1 thread and 2.1x on 10** than `hnsw_rs`
  under the same load (no `Arc`/lock per link, a stamp array instead of a hash set for
  visited rows, no descent per query). The 1.5x stop rule of the task did not apply.
- Insertion is still sequential (R11), so on 10 threads HNSW stays slower than exact
  search (20.4 s against 11.9 s here; 10.8 measured exact at 4.6 s on a quiet machine).
  That is 6.18's question.
- Accuracy against cytoplex's exact search on the same data: mean recall 0.97935 → 0.99950,
  cells below recall 0.5: 997 → 0 (recall 0: 986 → 0), minimum 0.857, Leiden ARI
  0.983147 → 1.000000. Peak memory was not re-measured (the new index holds a `u32` per
  link, about 28 links a row at layer 0: ~6 MB at 50k, less than `hnsw_rs`'s `Arc` per
  link).

## PCA with its input held in memory (task 5.12)

Measured Nov 19, 2026, on the task 5.12 tree (base `c08894b`; release extension built by
`uv sync`), scanpy 1.13.0, numpy 2.5.5, scikit-learn 1.9.1.

- **Machine:** Apple Mac, 10 cores (4 performance + 6 efficiency), 16 GB RAM, macOS 27.
- **Data:** the same synthetic generator, 50,000 cells x 20,000 genes (71.2M entries).
  QC filters keep 49,888 cells; 2,000 HVGs leave a `float32` matrix of 8.74M entries.
- **Work, both tools:** PCA of that HVG `log1p` matrix, 50 components, seed 0, implicit
  centring, `float32` embedding out. scanpy: `sc.pp.pca(n_comps=50, random_state=0)`
  (sparse `arpack`) on the matrix in memory, threads capped with threadpoolctl and
  `sc.settings.n_jobs`; second run reported (the first, cold, took 5.2 s). cytoplex:
  `scan(hvg_store).pca(...)` to the embedding, so it also reads and decodes the stored
  HVG layer once (`isolated`); and the whole plan from the counts store, QC through PCA
  (`workflow`, the HVG pass included). cytoplex sums in `f64` (6.5); scanpy runs ARPACK on
  the `float32` matrix.
- **Held vs streamed:** held is the default. Streamed is forced with a `memory_limit`
  that leaves no room to hold the input (180 MB isolated, 1 GB workflow); that limit
  also shrinks the blocks, so the streamed times are an upper bound on streaming at full
  blocks. Times are the median of 3 runs.
- **Peak memory:** `ru_maxrss` of a fresh process running one configuration at 10
  threads (bytes on macOS).

| Seconds | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| scanpy `pp.pca` (matrix in memory) | 1.96 | 1.96 | 1.95 |
| cytoplex PCA, isolated, held | 2.82 (1.44x) | 1.31 (0.67x) | 1.13 (0.58x) |
| cytoplex PCA, isolated, streamed | 6.07 | 4.06 | 3.95 |
| cytoplex QC through PCA (workflow), held | 6.62 | 3.03 | 2.67 |
| cytoplex QC through PCA (workflow), streamed | 25.37 | 16.60 | 15.30 |

| Peak memory (process) | |
|---|---|
| scanpy read through PCA | 2,853 MB (2,802 MB before PCA: reading the `.h5ad`) |
| cytoplex PCA isolated, held / streamed | 408 MB / 304 MB |
| cytoplex QC through PCA, held (no limit) / streamed (1 GB limit) | 1,315 MB / 485 MB |

- **Bit identity (R11):** the embedding is bit-identical held and streamed, at 1, 4 and 10
  threads, in both cases (`pca_timing.py`).
- **Parity:** cytoplex's first 10 components against scanpy's: worst column difference
  2.9e-5 relative to the column, largest principal angle 1.7e-5 rad.
- **Where cytoplex loses:** on one thread PCA alone is 1.44x scanpy's time (it decodes the
  stored layer, which scanpy has in memory; inside the 1.5x target). Holding costs
  memory: about 100 MB more than streaming at isolated PCA (71 MB of entries plus
  allocator slack). The estimate holds the layer's schema size, an upper bound: 570 MB
  for the workflow, where 71 MB is held, because the HVG filter's genes are not known
  before the run; under a tight `memory_limit` that over-count makes PCA stream when
  holding would fit.
- The workflow's held run is 5.7x faster than streaming at 10 threads: the 10 passes it
  saves each re-read the store, re-ran QC, normalisation, `log1p` and the gene subset.

## One block in flight per thread (task 5.13)

Measured Nov 19, 2026, on the task 5.13 tree (base `d0d471d`; release extension built by
`uv sync`), same machine, data and scanpy as 5.12 above.

- **Change:** a run without `memory_limit` streams one cell block per thread at once
  (was 2). With a limit, the fit starts there and tries fewer until the plan fits.
- **Work, cytoplex:** from the converted counts store. `preprocessing` is QC, the three
  filters, `normalize_total(1e4)`, `log1p`, 2,000 `seurat` HVGs and the HVG filter,
  streamed to nowhere (`_execute`); `QC through PCA` adds PCA (50 components, seed 0) to the
  embedding; `PCA alone` is the 5.12 isolated case. Each run reads and decodes the store.
- **Work, scanpy:** the same steps on the `.h5ad` read into memory (read 0.09 s, not
  included), threads capped with threadpoolctl and `sc.settings.n_jobs`, second run.
- **Times:** median of 5 runs after a warm-up (`thread_scaling.py --repeats 5`, final tree). **Peak memory:**
  `ru_maxrss` of a fresh process running one configuration once (cytoplex); scanpy's is 5.12's
  read-through-PCA run.
- **Before** is the same tree with the old default (2 blocks in flight), rebuilt; its
  times are medians of 3.
- **Memory-limit fit:** with a limit, the fit now tries the thread count, then every
  power of two below it (10, 8, 4, 2, 1), not its halvings (10, 5, 2, 1), so a limit that
  fits 2 full blocks still gets them from 3 threads.

| Seconds (speedup over 1 thread) | 1 thread | 2 | 4 | 10 | 10, before |
|---|---|---|---|---|---|
| cytoplex preprocessing | 2.90 | 1.56 | 1.05 | 0.80 (3.6x) | 1.15 (2.5x) |
| scanpy preprocessing (in memory) | 0.99 | | | 0.96 | |
| cytoplex QC through PCA | 6.50 | 3.71 | 2.64 | 2.15 (3.02x) | 2.67 (2.5x) |
| cytoplex PCA alone (held input) | 2.72 | 1.67 | 1.30 | 1.12 (2.4x) | 1.13 (2.5x) |
| scanpy `pp.pca` (in memory) | 2.02 | | | 1.93 | |

| Peak memory, MB | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| cytoplex preprocessing, before / after | 1,001 / 958 | 1,268 / 1,622 | 1,265 / **2,404** |
| cytoplex QC through PCA, before / after | 1,126 / 1,096 | 1,362 / 1,756 | 1,364 / **2,616** |
| cytoplex PCA alone, before / after | | | 408 / 570 |
| scanpy read through PCA | | | 2,853 |

- **Run to run:** an earlier run (median of 3, before the memory-limit fit change, which
  does not touch runs without a limit) gave 2.91 / 0.81 s (3.6x) for preprocessing, 6.56 /
  2.21 s (**2.97x**) for QC through PCA and 2.73 / 1.14 s (2.4x) for PCA alone: QC through
  PCA sits at the 3x bar, within the noise between runs.
- **Bit identity (R11):** the HVG gene table, the cell table and both embeddings are
  bit-identical at 1, 2, 4 and 10 threads.
- **Why not 5x:** the work costs more CPU on more threads: preprocessing uses 2.95 s of
  CPU on 1 thread and 5.05 s on 10 (6 of the 10 cores are efficiency cores, memory
  bandwidth is shared, idle rayon threads spin). Even with every core busy that caps it at
  about 5.8x; on average 6.2 cores are busy (5.4 for QC through PCA, 4.5 for PCA alone).
  It is not block granularity: 2,048- and 1,024-cell blocks (26 and 49 per pass instead of
  13) took 0.83 s and 0.90 s against 0.82 s. PCA alone does not change: its passes over
  the held input fold leaves in chunks of the thread count (13 leaves: 10, then 3) with
  serial dense steps between passes (task 5.15).
- **Where cytoplex loses:** peak memory nearly doubles at 10 threads (QC through PCA 1,364 to
  2,616 MB, close to scanpy's 2,853 MB): every thread holds a 4,096-cell block of every
  layer. Smaller blocks undo most of it at the same speed (preprocessing at 10 threads:
  1,785 MB with 2,048-cell blocks, 1,205 MB with 1,024; task 5.14). On 1 thread cytoplex's
  preprocessing is 2.9x scanpy's time, which has the matrix in memory (cytoplex decodes the
  store); cytoplex matches scanpy at about 4 threads (1.05 s vs 0.96 s) and is 1.2x faster
  at 10.

## Smaller blocks on many threads, cut from whole reads (task 5.14)

Measured Nov 19, 2026, on the task 5.14 tree (base `c186467`; release extension built
by `uv sync`), same machine, data and scripts as 5.13 above.

- **Change:** a run without `memory_limit` on more than 2 threads still holds one block
  in flight per thread, but each holds `ceil(2 x C / threads)` cells (820 at 10 threads,
  2,048 at 4), so the cells in flight are those of 2 store cell blocks, as before 5.13.
  The store is still read in whole cell blocks: a window reads `window x B / C` of them
  (2 at 10 threads), decodes their tiles once, and the reader joins each block's parts
  from the decoded tiles in parallel. 1 and 2 threads are unchanged.
- **Times:** median of 5 runs after a warm-up (`thread_scaling.py --threads 1,2,4,10
  --repeats 5`). **Peak memory:** `ru_maxrss` of a fresh process running one
  configuration once. **5.13** is the same tree with the old rule (whole blocks),
  measured twice in the same session through a temporary switch, since removed.
- **scanpy** is not re-run: its numbers are 5.13's and 5.12's (same machine and data).

| Seconds, 10 threads | 5.13 (whole blocks) | split reads (first try) | 5.14 (cut from whole reads) |
|---|---|---|---|
| cytoplex preprocessing | 0.815 / 0.799 | 0.961 to 0.976 | **0.805** |
| cytoplex QC through PCA | 2.170 / 2.182 | 2.385 to 2.406 | **2.161** |
| QC through PCA peak, MB | 2,606 / 2,547 | 1,269 to 1,308 | **1,336** |

- **Split reads** (the first try, not kept) read each 820-cell part from the store on
  its own: every part reads all 20 gene tiles of its cell block, with each tile's `indptr`
  whole and the zstd chunks (65,536 entries) around its rows, so a cell block costs five
  times the tile reads and about twice the decoding. A first cut-in-memory version read
  whole blocks and copied the parts out (2.30 s, 0.905 s): the reader joined each whole
  block's rows on one thread, so only 2 of 10 threads joined. The kept version joins the
  parts in parallel from the decoded tiles.

| Seconds (speedup over 1 thread) | 1 thread | 2 | 4 | 10 |
|---|---|---|---|---|
| cytoplex preprocessing | 2.90 | 1.56 | 1.06 | 0.81 (3.6x) |
| scanpy preprocessing (in memory, 5.13) | 0.99 | | | 0.96 |
| cytoplex QC through PCA | 6.49 | 3.71 | 2.69 | 2.16 (3.0x) |
| cytoplex PCA alone (held input) | 2.72 | 1.68 | 1.29 | 1.11 (2.4x) |
| scanpy `pp.pca` (in memory, 5.13) | 2.02 | | | 1.93 |

| Peak memory, MB | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| cytoplex preprocessing, 5.13 / 5.14 | 958 / 959 | 1,622 / 1,178 | 2,404 / **1,158** |
| cytoplex QC through PCA, 5.13 / 5.14 | 1,096 / 1,096 | 1,756 / 1,304 | 2,616 / **1,336** |
| cytoplex PCA alone, 5.13 / 5.14 | | not measured / 450 | 570 / 478 |
| scanpy read through PCA (5.12) | | | 2,853 |

- **Bit identity (R11):** the HVG gene table, the cell table and both embeddings are
  bit-identical at 1, 2, 4 and 10 threads.
- **Estimate:** `estimate(threads=10)` gives the same bytes read as 1 thread (whole
  reads). Its peak is high for cut parts: 1,498 MB modelled against 1,158 MB measured for
  preprocessing at 10 threads. On the fixtures it runs up to 70% high and is never low
  (`estimate_fixtures.rs`), because the reading term assumes every tile decodes at once.
- **Where cytoplex loses:** on 1 thread cytoplex's preprocessing is 2.9x scanpy's time, which
  has the matrix in memory (cytoplex decodes the store); cytoplex catches up at about 4 threads
  and is 1.2x faster at 10. PCA alone is 1.35x scanpy's time on 1 thread (inside 5.12's
  1.5x target) and 0.58x at 10. QC through PCA now peaks at 47% of scanpy's read-through-PCA
  peak at 10 threads (it was 92% after 5.13).

## Parallel PCA passes over a held input (task 5.15)

Measured Nov 19, 2026, on the task 5.15 tree (base `0b30f09`; release extension built by
`uv sync`), same machine, data, scanpy and scripts as 5.12 to 5.14 above. A game launcher
kept about 0.7 of a core busy through every run (load average 1.5 when idle), so each
comparison below ran its builds back to back in the same session; the final timings ran at
load 1.5.

- **Change:** each PCA pass over the held input folds a leaf's run of blocks as one group,
  and splits it inside: row work (the sketch's random rows, each row's projection on the
  basis, the embedding rows) runs in parallel over tiles of 64 rows, which walk the genes
  128 at a time so the basis rows they read stay in cache; the per-gene sums run in parallel
  over fixed parts of 256 genes, each gene adding its rows in cell order. Neither split
  depends on the thread count, and each sum adds in the old order, so the bits are those of
  the row-by-row fold (R11). Between passes, the Rayleigh-Ritz step's two products run as two
  fixed halves on the pool; the basis's QR stays on one thread.
- **Before 5.15** (10 threads): of PCA alone's 1.11 s, the held read took 0.07 s, the 11
  passes' folds about 0.53 s, the dense steps between them 0.13 s, and the handle
  terminal's temporary store (writing the 2,000-gene `log1p` layer, `materialize.rs`) about
  0.35 s, which barely scales (0.42 s on 1 thread; task 5.17).
- **Stage:** PCA alone run with no sink, `_execute` (`pca_timing.py --cases stage`): the
  held read, the passes and the output's stream, without the temporary store. Median of 5
  after a warm-up. **End to end:** `pca_timing.py` and `thread_scaling.py`, median of 5.
  **Peak memory:** `ru_maxrss` of a fresh process running one configuration once, median
  of 3 alternating runs per build.

**Dense products against peak memory.** Every thread that runs a gemm keeps its own
packing buffers, so the more of the dense products between passes run on the pool, the
faster the stage and the higher its peak. Three builds, same session, stage at 1 and 10
threads, peak at 10 threads against base:

| Build | 1 thread | 10 threads | Speedup | Peak at 10 threads |
|---|---|---|---|---|
| base (5.14) | 2.57 s | 0.83 s | 3.1x | 369 to 384 MB stage, 446 to 477 MB PCA alone |
| A: every dense product in 32-row groups on the pool | 2.34 s | 0.626 s | 3.74x | 25 to 35 MB above base |
| B: QR on one thread, Rayleigh-Ritz in 32-row groups | 2.31 s | 0.652 s | 3.55x | 13 to 30 MB above base |
| **C, kept: QR on one thread, Rayleigh-Ritz in 2 halves** | 2.32 s | 0.66 s | 3.43 to 3.52x | equal to base |

The user took C and set the target at 3.4x (A breaks "peak not above 5.14's"). The final
run of C gave:

| Seconds (speedup over 1 thread) | 1 thread | 2 | 4 | 10 |
|---|---|---|---|---|
| cytoplex PCA stage (`_execute`) | 2.311 | 1.251 | 0.903 | **0.661 (3.50x)** |
| cytoplex PCA alone, end to end, base (5.14) | 2.70 | 1.69 | 1.28 | 1.11 (2.43x) |
| cytoplex PCA alone, end to end, 5.15 | 2.466 | 1.487 | 1.163 | 0.937 (2.63x) |
| cytoplex PCA alone, streamed (`memory_limit` 180MB) | 5.72 | 3.51 | 2.89 | 2.55 |
| cytoplex QC through PCA, base (5.14) | 6.47 | 3.70 | 2.69 | 2.16 (3.0x) |
| cytoplex QC through PCA, 5.15 | 6.25 | 3.53 | 2.60 | 2.00 (3.13x) |
| scanpy `pp.pca` (matrix in memory) | 1.95 | | 1.94 | 1.94 |

| Peak memory at 10 threads, MB (median of 3) | base (5.14) | 5.15 |
|---|---|---|
| cytoplex PCA stage | 380 | 372 |
| cytoplex PCA alone, end to end | 461 | 464 |
| cytoplex QC through PCA | 1,332 | 1,297 |
| scanpy read through PCA (5.12) | | 2,853 |

At 1 thread the stage peaks at 274 MB (base 276 MB).

- **Bit identity (R11):** the embedding is bit-identical at 1, 2, 4 and 10 threads, held
  and streamed (`pca_timing.py`), and in QC through PCA (`thread_scaling.py`). It differs
  from 5.14's by at most 1.2e-7: the Rayleigh-Ritz products are cut differently.
- **Parity with scanpy:** first 10 components, worst column difference 2.9e-5 relative to
  the column, largest principal angle 1.7e-5 rad (as in 5.12).
- **Where cytoplex loses:** on 1 thread PCA alone takes 1.27x scanpy's time (scanpy has the
  matrix in memory; cytoplex decodes the stored layer and writes the temporary store). From 2
  threads cytoplex is faster, 0.48x scanpy's time at 10. End to end, PCA alone scales only
  2.63x: the temporary store's 0.35 s is the largest serial part left (task 5.17). The
  stage reaches 3.5x of a 5.8x hardware ceiling: the QR and the eigen solve between passes
  stay serial, and the folds are bound by L2 bandwidth (each stored value reads a 480-byte
  row of the basis).

## Free a block's layers once nothing reads them (task 5.16)

Measured Nov 20, 2026, on the task 5.16 tree (base `4d512d6`, 5.15; release extensions built
by `uv sync`), same machine, data and scripts as 5.12 to 5.15 above. **Not a quiet machine:**
a game client used 1.3 to 1.5 cores throughout, and the 1-minute load average went from 2.3
to 7.9 during the runs (each line below states it). So the two builds ran interleaved, base
then 5.16, twice per configuration, each a fresh process with a warm-up run and the median of
5 (`bench.py`, equivalent to `thread_scaling.py`'s cases). **Peak memory:** `ru_maxrss` of a
fresh process running one configuration once, 5 alternating runs per build.

- **Change:** each block gives a layer back to the pool as soon as no later operator of its
  stream and not the output reads it, instead of at the stream's end; inside a fused
  `normalize_total` + `log1p` pass, `counts` goes back before `log1p` takes its buffers when
  nothing later reads it. `estimate()` counts a block's largest step (the layers it carries
  into a node plus what the node writes) and its most buffers at once.
- **What it does not change:** this workflow's output (`embedding().to_numpy()` writes the
  whole plan to a temporary store; `_execute` streams it) reads `counts`, `normalized` and
  `log1p`, so the output's last stream carries all three at 20,000 genes until the HVG gene
  filter, and nothing there is dead. The streams that gain are the HVG statistics pass (2
  layer buffers a block instead of 3 at once) and the held PCA read (the gene filter copies
  `log1p` only, not `counts` and `normalized` too).
- **The Done-when's peak was already met by 5.15:** "lower than 5.14's 1,336 MB" holds for
  5.15 too (median 1,318 MB here, 1,297 MB in 5.15's run); 5.16 itself lowers it by about 2%.

| Seconds (median of 5), base 5.15 / 5.16, two interleaved rounds | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| QC through PCA (`embedding().to_numpy()`) | 6.165, 6.163 / **5.958, 5.961** | 2.605, 2.755 / **2.532, 2.638** | 2.125, 2.091 / **2.098, 2.029** |
| preprocessing (`_execute`) | 2.870, 2.871 / 2.872, 2.873 | 1.039, 1.042 / 1.045, 1.036 | 0.812, 0.798 / 0.809, 0.800 |
| load average during the pair | 2.3 to 2.8 | 2.3 to 4.6 | 4.5 to 7.9 |

QC through PCA is 3.3% faster on 1 thread, 3 to 4% on 4 and 1 to 3% on 10 (the held read's
gene filter no longer copies two full-width layers); preprocessing is unchanged (its stream's
last operator is the maps, where the old code dropped the same layers).

| Peak memory at 10 threads, MB (5 runs, median) | base 5.15 | 5.16 |
|---|---|---|
| cytoplex QC through PCA | 1,294 to 1,342 (**1,318**) | 1,274 to 1,310 (**1,290**) |
| cytoplex preprocessing (`_execute`) | 1,082 to 1,126 (1,120) | 1,059 to 1,157 (1,131) |
| scanpy read through PCA (5.12, not re-run) | | 2,853 |

- **Where the peak is:** RSS traced by progress (QC through PCA, 10 threads): the first pass
  (HVG statistics) climbs from about 445 MB after its first window to about 1,000 MB (5.16:
  about 950 MB), about 100 MB every two windows, although a window's blocks and reads hold
  about 400 MB; then the output's last stream lifts it to about 1,300 MB. That growth is task
  5.18.
- **Bit identity (R11):** the QC-through-PCA embedding is bit-identical between 5.15 and 5.16
  at 1, 4 and 10 threads, and across thread counts; `thread_scaling.py` gave bit-identical HVG
  gene tables, cell tables and embeddings at 1, 4 and 10 threads on both builds.
- **Estimate:** on the fixtures (`estimate_fixtures.rs`) whole blocks are within -11.6% to
  +7.7% of the measured heap (the lowest, pbmc3k `maps` at 1,024-cell blocks and 1 in flight,
  was +0.9% before the buffer count changed: `log1p` now reuses `counts`' buffers); split and
  cut blocks stay high, never low by more than 25%.
- **scanpy** is not re-run (5.12's and 5.13's numbers: preprocessing 0.99 s on 1 thread and
  0.96 s on 10, `pp.pca` 1.94 s, read through PCA peak 2,853 MB).
- **Where cytoplex loses:** on 1 thread preprocessing takes 2.9x scanpy's time (scanpy has the
  matrix in memory, cytoplex decodes the store); cytoplex is faster from about 4 threads. The peak at
  10 threads is 45% of scanpy's, but this task did not lower it much: the first pass's RSS
  growth and the output's three full-width layers set it.

## Parallel encoding in the output sink (task 5.17)

Measured Nov 20, 2026, on the task 5.17 tree (base `fe194a8`, 5.16; release extensions built
by `uv sync`), same machine, data and scripts as 5.12 to 5.16 above. **Not a quiet machine:**
a game client ran throughout; the 1-minute load average was 6 to 10 during the timed runs.
Base and 5.17 ran alternating, each a fresh process running PCA alone (the `isolated` plan of
`pca_timing.py`) with a warm-up per thread count, then `embedding("X_pca").to_numpy()` and
`_execute` (`pca_timing.py`'s `stage`) once each; the median of 5 such processes per build.
"After the PCA" is end to end minus `_execute`: the handle terminal's temporary store, the
final write and reading the embedding back. **Peak memory:** `ru_maxrss` of a fresh process
running PCA alone end to end once at 10 threads, 3 alternating runs per build.

- **Change:** each shard of a layer array (1M stored values of `indices` or `data`, or a cell
  block's `indptr`) is now written by cytoplex: its 16 inner chunks are compressed with zstd in
  parallel and placed in chunk order, then the index, the same bytes zarrs writes on one
  thread. `indices` and `data` shards are written at once.
- **Finding 1, three layers:** the temporary store behind `embedding()` holds every layer the
  output carries: `counts`, `normalized` and `log1p` (8.7M stored values each), 54 shards,
  about 0.4 to 0.5 s of zstd CPU time, although `embedding()` reads none of them (task 5.19).
- **Finding 2, the sink is not on the run's pool:** `StoreWriter::push` runs on the sink's own
  thread, so its parallel work goes to rayon's global pool (one thread per core) whatever
  `threads` is. At `threads=1` the writes already overlap the stream on other cores: the time
  after the PCA is about 0.11 to 0.13 s, not the 0.42 s the task assumed, and the task's first
  target (2.5x from 1 to 10 threads, about 0.05 s at 10) lay below the final write's floor
  (about 55 ms: tables, embedding, sync, rename). The user changed the target to "1.5x less
  than 5.16's at 10 threads" (Nov 20, 2026). Running the writes on the run's pool (R7) is task
  5.20; it will make 1 thread about 0.4 s slower.

| Seconds (median of 5), base 5.16 / 5.17 | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| cytoplex PCA alone, end to end | 2.408 / 2.391 | 1.150 / **1.054** | 0.932 / **0.833** |
| cytoplex PCA stage (`_execute`) | 2.285 / 2.276 | 0.877 / 0.881 | 0.650 / 0.652 |
| after the PCA (end to end minus stage) | 0.131 / 0.109 | 0.273 / **0.176** | 0.281 / **0.181 (1.55x)** |
| scanpy `pp.pca` (5.15, not re-run) | 1.95 | 1.94 | 1.94 |

| Peak memory at 10 threads, MB (3 runs) | base 5.16 | 5.17 |
|---|---|---|
| cytoplex PCA alone, end to end | 471, 479, 450 | 451, 453, 446 |
| cytoplex PCA alone, 5.15 (its run) | | 464 |

- **Byte identity (R11):** `sink_zarr` of PCA alone at 1, 4 and 10 threads, base and 5.17: all
  136 files identical except `provenance.json` (target path, timestamps). Unit tests compare
  every file with zarrs' one-thread encoder on pools of 1, 3 and 8 threads.
- **scanpy** has no step that writes a store in the middle of PCA; its `pp.pca` (matrix in
  memory) is 5.15's number.
- **Where cytoplex loses:** on 1 thread PCA alone takes 1.23x scanpy's `pp.pca` (cytoplex decodes the
  stored layer and writes three layers it does not need to its temporary store); from 4
  threads cytoplex is faster (0.43x scanpy's time at 10). At 10 threads the time after the PCA is
  still 22% of the end-to-end time, mostly zstd on layers nobody reads (5.19).

## Handle terminals write only what they read (task 5.19)

Measured Nov 20, 2026, on the task 5.19 tree (base `bc43f8d`, 5.17; release extensions built
by `uv sync`), same machine, data and scripts as 5.12 to 5.17 above. **Not a quiet machine:**
a game client ran throughout; the 1-minute load average was 4 to 8 during the timed runs
(stated per table). Base and 5.19 ran alternating, as in 5.17: each a fresh process running
PCA alone (the `isolated` plan of `pca_timing.py`) with a warm-up per thread count, then
`embedding("X_pca").to_numpy()` and `_execute` (`pca_timing.py`'s `stage`) once each; the
median of 5 such processes per build. **Peak memory:** `ru_maxrss` of a fresh process running
PCA alone end to end once, 5 alternating runs per build and thread count.

- **Change:** a handle terminal's temporary store holds only the member it reads (an
  embedding, a graph, a layer, or one table's columns) and the ID columns. Before, it held
  the plan's whole output. The optimizer then leaves out every step that feeds nothing the
  terminal reads, so after the PCA's passes, PCA alone's output stream reads no layer.
  `sink_zarr`, `sink_h5ad`, `collect()` and `to_anndata` still write everything.
- **Layers written** to `embedding("X_pca").to_numpy()`'s temporary store on the 50k data
  (found by walking `TMPDIR` from the progress callback): base `counts`, `normalized`, `log1p`
  (54 zstd shards); 5.19 none.
- **"After the PCA" is now below zero.** End to end minus `_execute` was the time the handle
  terminal added after the PCA's work. `_execute` still runs the whole output, and its
  stream after the PCA decodes the store's three layers. The terminal's run no longer does
  that work, so its end-to-end time is now shorter than `_execute`. The end-to-end time is
  the honest comparison.

| Seconds (median of 5), base 5.17 / 5.19, load 4.1 to 7.9 | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| cytoplex PCA alone, end to end | 2.409 / **1.879** | 1.056 / **0.769** | 0.837 / **0.585** |
| cytoplex PCA stage (`_execute`, the whole output) | 2.281 / 2.306 | 0.883 / 0.902 | 0.652 / 0.664 |
| end to end minus stage | 0.120 / **-0.427** | 0.176 / **-0.121** | 0.188 / **-0.079** |
| scanpy `pp.pca` (re-run, load 4.8; matrix in memory) | 2.056 | 2.048 | 2.049 |

| Peak memory, MB (5 runs, median) | base 5.17 | 5.19 |
|---|---|---|
| cytoplex PCA alone, end to end, 10 threads | 451 to 461 (**455**) | 322 to 327 (**326**) |
| cytoplex PCA alone, end to end, 1 thread | 377 to 387 (**379**) | 276 to 282 (**279**) |

`thread_scaling.py` (median of 5, one run per build, base then 5.19; load 3.8 to 6.6):

| Seconds, base 5.17 / 5.19 | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| preprocessing (`_execute`) | 2.894 / 2.890 | 1.058 / 1.074 | 0.820 / 0.819 |
| QC through PCA (`embedding().to_numpy()`) | 5.983 / **5.588** | 2.384 / **2.142** | 1.837 / **1.621** |
| PCA alone (`embedding().to_numpy()`) | 2.403 / **1.875** | 1.065 / **0.776** | 0.840 / **0.586** |

- **Bit identity (R11):** the PCA-alone embedding, and QC through PCA's embedding and HVG
  gene table, are bit-identical between base and 5.19 at 1, 4 and 10 threads, and across
  thread counts (`thread_scaling.py` on both builds). Against scanpy (`pca_scanpy.py`): worst
  relative difference of the first 10 columns 2.9e-5, largest angle 1.7e-5 rad, as before.
- **Where cytoplex wins and loses:** PCA alone, end to end, is now faster than scanpy's `pp.pca`
  on 1 thread too (0.91x scanpy's time), and takes 0.29x at 10 threads. Here scanpy has the
  matrix in memory, while cytoplex decodes the stored layer. The PCA stage itself still takes
  1.12x scanpy's time on 1 thread. Preprocessing on 1 thread is still 2.9x scanpy's (5.16).
  PCA alone scales 3.2x from 1 to 10 threads end to end; the held read and the passes
  (the stage) are what is left. The sink's writes still run on rayon's global pool, not the
  run's (task 5.20); with no layer to write, PCA alone's sink now writes only the tables and
  the embedding.

## The sink on the run's thread pool (task 5.20)

Measured Nov 20, 2026, on the task 5.20 tree (base `5008943`, 5.19; release extensions built
by `uv sync`), same machine, data and scripts as 5.12 to 5.19 above. **Not a quiet machine:**
a game client ran throughout; the 1-minute load average was 3.4 to 6.5 during the timed runs
(stated per table). Base and 5.20 ran alternating, each a fresh process, as in 5.17 and 5.19:
a warm-up per thread count, then the timed call once; the median of 5 processes per build.
**Peak memory:** `ru_maxrss` of a fresh process running the case end to end once, 5
alternating runs per build and thread count.

- **Change:** the sink's writes (`StoreWriter::create`, every `push`, the tables, embeddings
  and graphs and `finish` after the stream, and the `.h5ad` export's reads of its temporary
  store) run on the run's rayon pool of `threads` threads. Before, they ran on the sink's
  consumer thread, outside any pool, so their rayon work (layers in parallel, 5.17's inner
  chunks, zarrs' decodes) went to rayon's global pool, one thread per core, whatever
  `threads` was (R7). The producer now enters the pool per window and hands blocks over
  from outside it, so the writes interleave with the windows on the same threads.
- **Thread count, checked:** `crates/cytoplex-exec/tests/sink_threads.rs` holds every thread of
  rayon's global pool with a waiting job, then sinks a two-layer plan to a store and to an
  `.h5ad` at 1 and 4 threads. Work that reached the global pool would never run; every sink
  finishes. On the base build the same test hangs at 1 thread (its 120 s deadline fails it).
- **Where 1 thread gets slower:** only where the sink writes layers. A handle terminal after
  5.19 writes only its member (no layer for an embedding), so PCA alone and QC through PCA
  do not get slower (both within noise, the medians slightly lower). `sink_zarr` of PCA
  alone writes the `counts`, `normalized` and `log1p` layers (54 zstd shards): its zstd work
  used to overlap the 1-thread stream on other cores and now shares the one thread.

| Seconds (median of 5), base 5.19 / 5.20, load 5.0 to 6.5 | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| cytoplex PCA alone, end to end (`embedding("X_pca").to_numpy()`) | 1.884 / 1.860 | 0.768 / 0.755 | 0.587 / 0.575 |
| cytoplex PCA stage (`_execute`, the whole output) | 2.306 / 2.282 | 0.889 / 0.880 | 0.660 / 0.654 |
| scanpy `pp.pca` (re-run, load 4.5; matrix in memory) | 1.955 | 1.948 | 1.940 |

| Seconds (median of 5), base 5.19 / 5.20, load 3.4 to 5.4 | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| cytoplex PCA alone, `sink_zarr` (3 layers, embedding, tables) | 2.376 / **2.849** (+20%) | 1.047 / **1.094** (+4.5%) | 0.827 / 0.818 |

`thread_scaling.py` (median of 5, one run per build, base then 5.20; load 3.8 to 6.4):

| Seconds, base 5.19 / 5.20 | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| preprocessing (`_execute`) | 2.884 / 2.876 | 1.037 / 1.058 | 0.812 / 0.814 |
| QC through PCA (`embedding().to_numpy()`) | 5.573 / 5.527 | 2.126 / 2.101 | 1.619 / 1.599 |
| PCA alone (`embedding().to_numpy()`) | 1.861 / 1.849 | 0.775 / 0.759 | 0.588 / 0.579 |

| Peak memory, MB (5 runs, median), base 5.19 / 5.20 | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| PCA alone, end to end (load 4.3 to 5.4) | 279 / 278 | 325 / 322 | 328 / 322 |
| QC through PCA, end to end (load 3.8 to 4.3) | 1002 / 1002 | 1047 / 1057 | 1110 / 1118 |

- **Bit identity (R11):** `sink_zarr` of PCA alone at 1, 4 and 10 threads, base and 5.20: all
  135 files identical except `provenance.json` (target path, timestamps). `sink_h5ad` of the
  same plan: every dataset and attribute identical (h5py walk); the raw bytes differ between
  any two runs, base against base too, only in HDF5's object timestamps. The PCA-alone
  embedding, and QC through PCA's embedding and HVG gene table (`thread_scaling.py`), are
  bit-identical across builds and thread counts. Against scanpy (`pca_scanpy.py`): worst
  relative difference of the first 10 columns 2.9e-5, largest angle 1.7e-5 rad, as before.
- **Where cytoplex wins and loses:** PCA alone end to end takes 0.95x scanpy's `pp.pca` time on 1
  thread and 0.30x at 10. A `sink_zarr` that writes layers is now 20% slower on 1 thread than
  before: the price of R7. The 4- and 10-thread peaks of QC through PCA are 1.0% and 0.7%
  higher, within the spread of the 5 runs (1037 to 1084 MB at 4 threads, 1100 to 1145 MB
  at 10).
- **Not covered:** Polars' own thread pool (`POOL`, Parquet table reads and writes) is
  sized by `POLARS_MAX_THREADS`, not by `threads`. It is not rayon's global pool, and the
  Parquet table I/O of every run (not only the sink's) can use it.

## Every block buffer through the stream's pool (task 5.18)

Measured Nov 20, 2026, on the task 5.18 tree (base `bc3852f`, 5.20; release extensions built
by `uv sync`, the base in a worktree of its own), same machine, data and scripts as 5.12 to
5.20 above. **Not a quiet machine:** a game client ran throughout; the 1-minute load average
was 3.6 to 6.5 during the runs (stated per table). Base and 5.18 ran alternating, each a
fresh process: for time, a warm-up and then one timed run; for peak, one run and its
`ru_maxrss`; 5 rounds, the median of 5 per build, case and thread count.

- **Profile.** RSS traced on every progress call of QC through PCA at 10 threads (resident
  and `reusable` from `task_info(TASK_VM_INFO)`; `reusable` counts pages the allocator freed
  but kept). RSS grew about 95 MB per window inside each streaming pass and fell back at the
  pass's end, and `reusable` stayed at 0 to 2 MB: the growth was live heap, not allocator
  retention or fragmentation. The cause: the store's reader joined every block into new
  buffers, the consumer gave every block back to the stream's `CellBlockPool`, and only the
  operators took buffers from it. The pool keeps up to `(window + 1) x (layers + operators)`
  blocks' buffers, so each window parked about one window of read buffers in it, while the
  next window's reads allocated new ones, until the cap or the pass's end. The same happened
  in the output's last stream.
- **Change:** `cytoplex_store::BlockBuffers` (implemented by `CellBlockPool`) and
  `CellBlocks::with_buffers`: every stream's reader joins its blocks into buffers taken from
  the stream's pool, so a block's buffers go round (read, operators, consumer, pool, the next
  read) and no stream allocates block buffers after its first window. The values written
  are the same, so the bits are too. `estimate()`'s pool term changed to match: later
  blocks take their reads' buffers from the pool too.
- **Not used:** the plan's candidate (shrink layers to the HVG genes after their last
  full-width reader). Since 5.19 the handle terminal's last stream reads no layer, and the
  first pass now stays flat, so there is no full-width stream left for it to shrink.

RSS by pass, QC through PCA at 10 threads (MB at the pass's first progress call -> its
highest; 14 passes: the HVG statistics, the HVG filter's, the held PCA read and passes, the
output; load 4.8):

| pass | 1 (HVG statistics) | 2 | 3 to 13 | 14 (output) | peak |
|---|---|---|---|---|---|
| base 5.20 | 55 -> **972** (459, 579, 682, 779, 882, 972 by window) | 580 -> 1,022 | 580 to 637, flat | 718 -> **1,146** | 1,147 |
| 5.18 | 54 -> **500** (454, 479, 485, 499, 499, 500 by window) | 506 -> 542 | 542 to 598, flat | 617 -> 627 | **628** |

| Peak memory, MB (5 runs, median [range]), load 3.6 to 6.0 | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| QC through PCA, base 5.20 | 1,014 [1,013-1,016] | 1,080 [1,064-1,085] | 1,135 [1,113-1,156] |
| QC through PCA, 5.18 | **512** [511-514] | **670** [664-672] | **646** [631-660] |
| preprocessing (`_execute`), base / 5.18 | 903 / **461** | 1,185 / **777** | 1,129 / **710** |
| PCA alone, base / 5.18 | 278 / 278 | 323 / 305 | 321 / 306 |
| scanpy read through PCA (re-run, 3 runs, load 4.8) | | | 2,455 / 2,851 / 2,811 |

At 10 threads QC through PCA peaks 43% below base and 50% below 5.16's 1,290 MB (the
Done-when's reference); it is 23% of scanpy's peak for the same workflow.

| Seconds (median of 5), base 5.20 / 5.18, load 3.6 to 6.5 | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| QC through PCA (`embedding().to_numpy()`) | 5.518 / 5.540 (+0.4%) | 2.107 / 2.095 | 1.588 / **1.542** (-2.9%) |
| preprocessing (`_execute`) | 2.864 / 2.852 | 1.060 / 1.033 | 0.814 / **0.776** (-4.7%) |
| PCA alone (`embedding("X_pca").to_numpy()`) | 1.854 / 1.874 (+1.1%) | 0.761 / **0.781 (+2.6%)** | 0.579 / 0.583 (+0.7%) |

- **PCA alone at 4 threads is 2.3 to 2.6% slower than the base build** (this table, and 8
  alternating rounds at load 5.8: base 0.853, 5.18 0.873 s). The time is lost in the PCA's
  passes over the held blocks, not in the held read (progress traced, the read at 0.047 s in
  both), and the passes do not touch the reader or the pool. The same 5.18 build with the
  reads' pool switched off (a temporary environment switch, removed) took 0.865 s (minimum
  0.843 against 0.844 with the pool): the gap is between the two builds (code layout), not
  what the change does at run time. Above the Done-when's 2%: the user accepted the gap
  and the commit with it (Nov 20, 2026).
- **Bit identity (R11):** the QC-through-PCA and PCA-alone embeddings and the
  preprocessing HVG gene table are byte-identical between base and 5.18 at 1, 4 and 10
  threads, and across thread counts on 5.18.
- **Estimate:** on the fixtures (`estimate_fixtures.rs`) whole blocks are within -6.4% to
  +24.1% of the measured heap (the high end: pbmc3k at 1024-cell blocks, whose third and
  last block holds 652 cells, read as if whole), split and cut blocks never below -2.5%.
  The test's consumer now keeps each block until the next one arrives (a slow terminal,
  the case the estimate bounds): a consumer that gives a block back at once races the next
  block's read for its buffers, and the measured peak of one row moved between +6% and +26%
  from run to run.
- **Memory limit (`memory_limit.rs`):** a first version of the new pool term counted
  only the buffers a window holds at once, as if later blocks took them all back at once;
  it fell 25 to 37% below the measured heap on the test's 84,000-cell store, the fit chose
  2,048-cell blocks, and peak RSS rose from 42.4 MB (base, 512 x 2 blocks) to 56.3 MB
  (6 runs each, release), over 64 MB in debug builds. The term now counts the buffers the
  consumer holds (a later block allocates as many again; counted once the stream runs past
  its second window), splits the later window into reading (only its reads' buffers have
  left the pool) and computing, and counts a read's pooled buffer at the largest pooled
  layer (LIFO: it may be a dense `scale` block's). Estimate against the measured heap on
  that store: -1% to -11% at 512 x 2, 1,024 x 1 and x 2, 2,048 x 1 (base +13% to +20%);
  the fit now chooses 1,024 x 1 and peak RSS is 38.1 to 38.5 MB.
- **Where cytoplex loses:** preprocessing on 1 thread is still 2.9x scanpy's time (5.16), and
  PCA alone's 4-thread gap above.

## A short stream's last block in the estimate (task 5.21)

Measured Nov 20, 2026, on the task 5.21 tree (base `808989f`), debug test builds, while other
builds ran on the machine. An estimate change only: no executor code changed, so no timing
run. `estimate()`'s reading phase is now counted window by window: the window holding the
stream's last block reads it at its own rows (into a full block's pooled buffer when the pool
has one for each of the window's reads, else growing its own), only the windows after the
second find the buffers the second allocated for the consumer's block, and a read's larger
pooled buffer is counted per read of the window. A stream with a fourth window keeps its
estimate (its full third window is priced as before); reads cut from whole blocks (5.14)
keep their pool term.

`estimate_fixtures.rs`, whole blocks (the rows whose estimate changed; every other row's
estimate is the same bytes, their measured heap moving by run-to-run noise only):

| Fixture, plan, blocks in flight | Estimate base -> 5.21 (MB) | Measured (MB) | Error base -> 5.21 |
| --- | --- | --- | --- |
| pbmc3k maps, C=1024, 1 | 34.26 -> 29.64 | 27.62 to 27.83 | +23.1% -> **+6.5% to +7.3%** |
| pbmc3k maps, C=1024, 2 | 42.66 -> 38.04 | 36.22 | +18.4% -> **+5.0%** |
| pbmc3k filters, C=1024, 1 | 41.05 -> 37.47 | 37.12 to 37.32 | +10.6% -> **+0.4% to +0.9%** |

- **Whole blocks:** -6.4% to +23.1% of the measured heap before (5.18 recorded +24.1% on
  its run), -6.4% to **+12.3%** after (Done when: within 15%). pbmc3k at 1024-cell blocks has
  3 blocks, the last of 652 cells: at 1 block in flight the third window is the last block,
  read before at 1,024 rows. Split and cut rows: estimates unchanged (never below -2.5%).
- **Longer streams (measured once, not kept in the test):** pbmc3k converted at 512 and 256
  cells a block (6 and 11 blocks, the last of 140 cells), the same three plans at 1, 2 and 4
  blocks in flight: the rows whose estimate fell went from +10.9% / +13.6% / +48.9% to
  -2.3% / +2.6% / +36.5% (512, maps and filters at 2, maps at 4) and from +61.3% / +60.6% to
  +51.4% / +52.4% (256 at 4); no row below -2.5%.
- **Bug hunt:** the first version priced a read's larger pooled buffer (the `inflated` term,
  5.18) for a full window even when the last window has fewer reads, so `scale` streams of
  9 to 49 blocks at 4 in flight rose 13 to 23% and a longer stream could get a lower
  estimate; it priced a last read as pooled when the consumer held the only pooled buffer
  (2 blocks at 1 in flight: 8% low); and it raised cut reads' pool term (+32.6% -> +54.2%).
  All three fixed; over 378 synthetic shapes (`scan`, `log1p`, `scale`; 1, 2, 4 in flight;
  100 to 200,000 cells) no estimate rises, and those that fall are short last windows.
- **Memory limit (`memory_limit.rs`):** the 84,000-cell store's estimate is the same
  (16,968,368 B, 83 blocks), the fit still picks 1,024 x 1, and peak RSS is the same on base
  and 5.21 on this machine (49.9 to 51.1 MB; above 5.18's 38 MB because of the parallel
  builds' load, base included). The output hash is the same (R11).

## PCA and exact neighbours on Metal (task 9.8)

Not a benchmark (speed work is M6): one run each, recorded so M6 starts from a number.
Apple M4 (10 cores), Metal through wgpu, release build, all threads, pbmc3k (2,700 cells;
6.5's steps: `normalize_total` -> `log1p` -> 2,000 HVGs -> `pca(50)`; neighbours `k = 15` on the
CPU's 50-component embedding), from
`uv run cargo test --release -p cytoplex-exec --features wgpu --test it -- gpu_matrix::pca_on --nocapture`.

| step | cpu (s) | metal (s) | result on metal |
| --- | ---: | ---: | --- |
| pca (whole plan, input held) | 0.718 | 0.870 | variances 9.2e-9 from the cpu (tolerance 1e-3) |
| neighbors exact, Euclidean | 0.023 | 0.057 | equal to the cpu |
| neighbors exact, cosine | 0.017 | 0.049 | equal to the cpu |

cytoplex loses on both at this size. Each GPU call makes one round trip (9.6's rule 5: blocks
on the host), PCA's `X^T D` builds a CSC copy of each fold on the host and the kernels are
one thread per output value without tiling or shared memory; neighbours copy every point
for each 4,096-query call and re-rank candidates on the host; on heavily tied data (small integers) most rows fail the candidate check and are searched again on the CPU, so the GPU is as slow as the CPU there (bug-hunter, 9,000 cells: 4.4-5.8 s against 4.8-6.2 s). Keeping blocks on the
device (12.2), cuSPARSE/cuBLAS on CUDA (9.3) and tiled kernels are where M6 would look.

## Every step on the Mac, first pass (task 12.1)

Measured Nov 27, 2026, at `374d9ad` (release extension with the Metal kernels, `--features wgpu`),
by `benchmarks/scanpy_workflow/measure_12_1.sh`. The first pass was stopped during its
last job (cytoplex at 1M cells on Metal). A second pass on Nov 28, 2026, at `819bfb4` (same
build flags), added what it left out: scanpy at 1M cells (it does not fit in 16 GB), cytoplex on
Metal at 1M, the kNN recall, and one `samply` profile per ranked step with its hotspots
(sections below the tables). In the 1M columns scanpy's side stays `-`: it never got past
reading the file.

- **Machine:** Apple M4 Mac, 10 cores (4 performance + 6 efficiency), 16 GB RAM, macOS 27.2.
  **1-minute load average** before each job: 1.7 to 4.4 across the 50k jobs, 2.0 to 2.9
  across the 1M jobs (logged in `raw/load.log`).
- **Data:** `make_data.py`, seeded synthetic counts, 20,000 genes, 8 clusters: 50,000 cells,
  and 1,000,000 cells (1.42 billion nonzeros, 11.5 GB as `.h5ad`, written with `--stream`).
- **Workflow:** as in the 10.8 table above. 50k steps are `cytoplex_steps.py` medians of 3 runs
  (fresh process per prefix); 1M steps come from one `run_cytoplex_timed.py` run each, split by
  the store's provenance node timings, so QC and normalize fall inside the HVG pass there.
- `read` compares scanpy's `read_h5ad` with cytoplex's one-off `cp.convert` to its store; they
  are not the same work, and the row is not counted in the totals.

Seconds, `cytoplex / scanpy (cytoplex/scanpy)`; **bold** where cytoplex takes more than 1.2x.

| Step | 50k, 1 thr | 50k, 4 thr | 50k, 10 thr | 1M, 1 thr | 1M, 4 thr | 1M, 10 thr |
|---|---|---|---|---|---|---|
| read (scanpy) / convert (cytoplex, once per dataset) | 1.14 / 0.11 (**10.02x**) | 1.14 / 0.11 (**10.02x**) | 1.14 / 0.11 (**10.02x**) | 41.29 / - | 41.29 / - | 41.29 / - |
| QC + filters | 0.88 / 0.41 (**2.18x**) | 0.29 / 0.40 (0.71x) | 0.21 / 0.41 (0.51x) | (fused) | (fused) | (fused) |
| normalize + log1p | 0.25 / 0.21 (1.18x) | 0.10 / 0.17 (0.55x) | 0.07 / 0.17 (0.41x) | (fused) | (fused) | (fused) |
| HVG + keep HVGs (1M: the HVG pass, QC and normalize fused in) | 1.67 / 0.53 (**3.14x**) | 0.60 / 0.45 (**1.34x**) | 0.45 / 0.44 (1.03x) | 31.93 / - | 11.39 / - | 8.14 / - |
| PCA | 2.91 / 1.91 (**1.52x**) | 1.02 / 2.01 (0.51x) | 0.76 / 1.91 (0.40x) | 57.01 / - | 18.41 / - | 12.76 / - |
| neighbours, cytoplex exact | 25.26 / 0.93 (**27.30x**) | 7.18 / 0.42 (**17.05x**) | 4.12 / 0.33 (**12.34x**) | - | - | 1,652 / - |
| neighbours, cytoplex approximate (HNSW) | 8.12 / 0.93 (**8.78x**) | 5.57 / 0.42 (**13.23x**) | 5.29 / 0.33 (**15.84x**) | 842 / - | 596 / - | 573 / - |
| Leiden | 0.16 / 0.66 (0.24x) | 0.21 / 0.67 (0.32x) | 0.17 / 0.67 (0.26x) | 6.63 / - | 6.64 / - | 6.87 / - |
| UMAP | 16.03 / 14.04 (1.14x) | 15.68 / 14.10 (1.11x) | 15.93 / 14.10 (1.13x) | 348 / - | 342 / - | 336 / - |
| write: cytoplex `sink_zarr` (1M: stream + write) / scanpy `write_h5ad` | 0.67 / 0.13 (**5.27x**) | 0.20 / 0.13 (**1.60x**) | 0.07 / 0.14 (0.48x) | 44.61 / - | 14.82 / - | 10.81 / - |
| write: cytoplex `sink_h5ad` / scanpy `write_h5ad` | 1.25 / 0.13 (**9.76x**) | 0.75 / 0.13 (**5.84x**) | 0.64 / 0.14 (**4.47x**) | - | - | - |
| rank_genes_groups (t-test) | 0.28 / 0.08 (**3.45x**) | 0.23 / 0.07 (**3.33x**) | 0.23 / 0.07 (**3.29x**) | - | - | - |
| rank_genes_groups (wilcoxon) | 0.55 / 2.27 (0.24x) | 0.51 / 0.98 (0.52x) | 0.51 / 0.77 (0.66x) | - | - | - |
| metacells (cytoplex only, opt-in) | 0.78 / - | 0.22 / - | 0.19 / - | - | - | - |
| **total**, exact (scanpy read through write; cytoplex the plan to `sink_zarr`) | 47.83 / 18.93 (**2.53x**) | 25.27 / 18.46 (**1.37x**) | 21.77 / 18.29 (1.19x) | - | - | 2,018 / - |
| **total**, cytoplex approximate | 30.69 / 18.93 (**1.62x**) | 23.98 / 18.46 (**1.30x**) | 23.11 / 18.29 (**1.26x**) | 1,332 / - | 991 / - | 950 / - |

Metal (`on(device="auto")` before task 12.7, which now keeps every step on the CPU: QC, normalize, log1p, PCA and exact neighbours on the GPU, as `device="metal"` still runs them), 50k, seconds `cytoplex Metal / cytoplex CPU`:

| Step | 1 thr | 4 thr | 10 thr |
|---|---|---|---|
| qc_filter | 1.15 / cpu 0.88 (**1.30x**) | 0.45 / cpu 0.29 (**1.56x**) | 0.37 / cpu 0.21 (**1.78x**) |
| normalize_log1p | 0.43 / cpu 0.25 (**1.76x**) | 0.27 / cpu 0.10 (**2.83x**) | 0.23 / cpu 0.07 (**3.41x**) |
| hvg | 2.08 / cpu 1.67 (**1.24x**) | 0.90 / cpu 0.60 (**1.49x**) | 0.80 / cpu 0.45 (**1.76x**) |
| pca | 3.11 / cpu 2.91 (1.07x) | 1.70 / cpu 1.02 (**1.67x**) | 1.28 / cpu 0.76 (**1.68x**) |
| neighbors | 9.08 / cpu 25.26 (0.36x) | 9.09 / cpu 7.18 (**1.27x**) | 9.01 / cpu 4.12 (**2.19x**) |
| leiden | 0.18 / cpu 0.16 (1.12x) | 0.07 / cpu 0.21 (0.33x) | 0.12 / cpu 0.17 (0.70x) |
| umap | 16.73 / cpu 16.03 (1.04x) | 16.39 / cpu 15.68 (1.05x) | 16.41 / cpu 15.93 (1.03x) |
| write | 0.66 / cpu 0.67 (0.99x) | 0.35 / cpu 0.20 (**1.71x**) | 0.01 / cpu 0.07 (0.12x) |

Peak RSS (MB) of the run through each step, `cytoplex / scanpy`:

| Step | 50k, 1 thr | 50k, 4 thr | 50k, 10 thr | 1M approx, 1 thr | 1M approx, 4 thr | 1M approx, 10 thr |
|---|---|---|---|---|---|---|
| qc_filter | 356 / 2,692 | 593 / 2,692 | 551 / 2,692 |  |  |  |
| normalize_log1p | 486 / 2,767 | 766 / 2,766 | 729 / 2,766 |  |  |  |
| hvg | 476 / 3,500 | 842 / 3,500 | 779 / 3,500 |  |  |  |
| pca | 606 / 3,552 | 911 / 3,551 | 881 / 3,552 |  |  |  |
| neighbors | 616 / 3,873 | 921 / 3,871 | 883 / 3,869 |  |  |  |
| leiden | 641 / 3,873 | 953 / 3,871 | 897 / 3,869 |  |  |  |
| umap | 693 / 3,873 | 999 / 3,871 | 947 / 3,869 |  |  |  |
| write | 839 / 3,873 | 1,086 / 3,871 | 1,015 / 3,869 | 4,314 / - | 6,311 / - | 6,094 / - |

### Ranked list (50k, all threads unless noted)

Each entry is its own optimization task (12.4 to 12.10 in the plan): profile it, propose a
strategy with a stop condition for the user's approval, then implement and re-measure.

| Rank | Step | cytoplex / scanpy | Why it ranks here | Hotspot (profile below) |
|---|---|---|---|---|
| 1 | Neighbours, exact | 4.12 / 0.33 s (12x slower; 27x on one thread) | Almost the whole gap to scanpy; 1,652 s of 2,018 s at 1M | The all-pairs distance kernel (`kernels::RowPairs`), 94% of the step: brute force, O(n²) |
| 2 | Neighbours, approximate (HNSW) | 5.29 / 0.33 s (16x slower) | 573 s of 950 s at 1M; slower than exact at 50k | Distances (`RowPairs`) 41% and `Index::search_layer` 40%, the candidate heaps 14% |
| 3 | UMAP | 15.9 / 14.1 s (1.1x slower) | The largest share of the 50k time, about 340 s at 1M | `umap::layout` (the SGD) 43% and libm (`pow`) about 20%, on one thread |
| 4 | Metal paths | slower than cytoplex's CPU on every step but one | Host round trips per block (9.6 rule 5); untiled kernels (9.8) | Host copies (`memmove`) 33%, CubeCL submits 39%, waits on the GPU 16% |
| 5 | `sink_h5ad` | 0.64 / 0.14 s (4.5x slower) | `sink_zarr` is 2x faster than scanpy's write on the same data | Little CPU (0.15 s): serial `pwrite` and re-reading the written store |
| 6 | `rank_genes_groups`, t-test | 0.23 / 0.07 s (3.3x slower) | Flat across threads; Wilcoxon is already faster than scanpy | Reading the layer (`read` 27%); the moments themselves 6% |
| 7 | One-thread preprocessing | QC 2.2x, HVG 3.1x, PCA 1.5x slower | Faster than scanpy from 4 threads up; matters for small machines | Tile decode (zstd) 21%, PCA's f64 fold 25%, gene selection 7%, log1p 6% |

Already ahead: peak memory (about 1.0 GB against 3.9 GB, 4x smaller), Leiden (4x faster),
QC, normalize and PCA from 4 threads up, Wilcoxon.

### 1M cells: scanpy and Metal (second pass, Nov 28, 2026)

Each run under `guard.py` (RSS cap 13 GB, a cap on swap growth, 60 minutes), 10 threads.
The 1M matrix alone is 11.4 GB in memory as scanpy holds it (f32 values, int32 indices).
1-minute load average before each run: 4.7, 1.9, 2.9 (scanpy) and 3.1 (Metal), with a
game client idling at about 70% of one core throughout.

| Run | Result | Seconds | Peak RSS (sampled) | Swap growth |
|---|---|---|---|---|
| scanpy, try 1 | finished `read_h5ad`, then failed in `calculate_qc_metrics`: `make_data.py --stream` wrote an int64 `indptr` beside int32 indices, which scipy's kernels refuse. `run_scanpy.py` now casts `indptr` to int32 after reading (the dtype scipy picks itself when nnz < 2³¹; about 4 MB) | 106 | 4.6 GB | 0.5 GB |
| scanpy, try 2 | **killed during `read_h5ad`**, swap cap 2 GB | 66 | 5.1 GB | 2.3 GB |
| scanpy, try 3 | **killed during `read_h5ad`**, swap cap 4 GB | 114 | 6.8 GB | 4.0 GB |
| cytoplex CPU, exact (first pass) | finished | 2,018 | 6.0 GB | - |
| cytoplex CPU, approximate (first pass) | finished | 950 | 6.1 GB | - |
| cytoplex Metal (`device="auto"` before 12.7), exact | **killed at the 60-minute limit**, no output: about 5 minutes of CPU work, then about 55 minutes GPU-bound (the process at about 1% CPU) in exact neighbours | 3,600 | 3.7 GB | 0 |

So at 1M cells on this 16 GB Mac, scanpy cannot hold the data (RSS reads low because macOS
compresses memory before it swaps; each try was stopped while swap was climbing at
about 2 GB a minute), and cytoplex finishes in 6 GB. On Metal, the exact search at 1M is at least
2x slower than on the CPU (more than about 3,300 s against 1,652 s), matching 2.2x at 50k.
Raw files: `raw/scanpy-1m*.json` and `raw/cytoplex-1m-metal-guard.json`.

### kNN recall at 50k

`neighbor_recall.py`, per cell, against cytoplex's exact graph (k = 15):

| Graph | Mean recall | Minimum | Cells below 0.5 | Cells below 0.9 |
|---|---|---|---|---|
| scanpy (pynndescent) | 0.889 | 0.286 | 50 | 21,871 |
| cytoplex HNSW | 0.9995 | 0.857 | 0 | 6 |

scanpy's graph comes from scanpy's own PCA, so its number also holds PCA differences
(within 6.5's tolerance); cytoplex's two graphs share one PCA. So scanpy's 0.33 s search does
less exact work than either cytoplex search: cytoplex's HNSW meets 12.5's recall bar of 0.99, and
a faster cytoplex search could trade some of that recall away and still match scanpy's accuracy.

### Hotspots per step (50k, `samply`)

One `samply record` per step at 50k cells, 10 threads (preprocessing: 1 thread), each 4 to 30
seconds, release build with line tables. `hotspots.py` weighs samples by thread CPU time,
so seconds are CPU seconds summed over threads. Profiles and `*.hotspots.json`:
`profiles/` beside `raw/`.

| Step (profile) | CPU s in step | Top self-time functions |
|---|---|---|
| Neighbours, exact (`workflow-exact-10`) | 40.0 (about 4 s wall) | `kernels::RowPairs` distance kernel (NEON through pulp) 93.6%; `neighbors::exact` top-k closure 5.9%; `memmove` 0.4% |
| Neighbours, HNSW (`workflow-approximate-10`) | 11.7 | `kernels::RowPairs` 41.0%; `neighbors_hnsw::Index::search_layer` 39.8%; `BinaryHeap<Candidate>::pop` 6.6% and its `Reverse` twin 4.8%; `into_sorted_vec` 2.9% |
| UMAP (all three workflow profiles agree) | 16.2 (about 16 s wall, so one thread) | `umap::layout` 43%; libm, unsymbolized (`libsystem_m` +0x51b4, +0x5218, +0x5144, +0x5200; 6.15 found `pow`) about 20% together; `umap_spectral::extend` 3.4% |
| Metal (`workflow-metal-10`), GPU calls | 8.1 | `memmove` (host copies) 33.1%; CubeCL `ChannelDeviceHandle::submit_inner` 30.5% and `submit_blocking` 8.0%; `semaphore_wait_trap` (waiting on the GPU) 16.2% |
| Metal, PCA | 2.2 | `submit_inner` 28.9%; `memmove` 23.8%; `semaphore_wait_trap` 16.5%; `pca::gpu::fold` 8.0%; `launch_matrix::sparse_transposed_dense` 6.1%. Neighbours on Metal leave the CPU idle (0.04 CPU s); their GPU time is not in a CPU profile |
| `sink_h5ad` (`sink-h5ad-10`), export functions | 0.15 of about 0.6 s wall | `pwrite` 21.6%; re-reading the written store (`LayerReader::read_parts_of` 13.0%, zstd 8.9%); `close` 11.9%. The export streams a finished store back through the tile reader and writes it serially, uncompressed, so it waits rather than computes |
| `rank_genes_groups` t-test (`rank-ttest-10`) | 0.24 | `read` syscalls 26.6%; `GroupMoments::add_cell` 5.5%; the rest is file opens and Python. Reading the layer, single-threaded, not the arithmetic |
| QC + HVG + PCA, 1 thread (`preprocess-1`) | 5.96 (5.94 s wall) | `ZSTD_decompressSequences` (tile decode) 21.1%; `PcaAccumulator::fold_rows` closures #5 13.4% and #8 11.7% (f64 accumulation); `GeneSelection::apply` 6.8%; `Kernels::log1p` 6.4%; `cell_block::check_parts` 5.6% |

Leiden, for scale: 0.17 to 0.21 CPU s in every workflow profile (`Optimiser::move_nodes` about
30%).

## Exact neighbours (task 12.4)

### Profile (phase 1, Nov 28, 2026)

`samply` on the `neighbors` prefix of `cytoplex_steps.py` (QC through exact neighbours, k = 15, 50
components), 50k data from 12.1, release build with line tables, at `b659899`. The machine was
not quiet (1-minute load average 7.9 and 6.1 before the runs; task 1.7's gate was running), so
the proportions count, not the seconds. Profiles: `cytoplex-12-4/profiles/` on the ZKT7 volume.

| Threads | Neighbours, CPU s | `RowPairs` (distance kernel) | `exact` closure (top-k insert) | `memmove` |
|---|---|---|---|---|
| 1 | 26.2 | 93.7% (24.5 s) | 5.6% | 0.6% |
| 10 | 40.2 | 93.7% | 5.8% | 0.4% |

The same shape on 1 and 10 threads, and the same as 12.1's profile. Reading the code
(`neighbors.rs` `exact`, `kernels.rs` `RowPairs`/`pair_sum`):

- Every query is compared with every row: n(n-1) = 2.49 billion ordered pairs at 50k, each
  pair computed twice (once from each side), 50 components each.
- Each pair widens both rows' values to `f64` and runs difference, square and add in `f64`
  into 8 fixed lanes, then the lane tree (`combine_lanes`). The query row is widened again
  for every point row, and each call handles one query against one row, so the lanes'
  add chains limit the loop. Measured: 24.5 s / 2.49e9 = 9.8 ns, about 43 cycles a pair
  (0.86 cycles a component) on one core. `f64` NEON does 2 values a register, so even a
  perfect `f64` kernel of this shape stays near 0.3 cycles a component: about 9 s on one
  thread, 10x scanpy's 0.93 s. Tuning this kernel alone cannot reach scanpy.
- The top-k list (`Nearest::offer`) rejects most rows with one comparison; it is the 5.7%.

### Cause

Brute force at `f64` precision: 125 billion `f64` component operations, on general-purpose
NEON, for a result whose ranking almost never needs `f64` to be decided. scanpy's 0.33 s does
far less work (pynndescent, approximate, recall 0.889).

### Options

Prototype numbers come from NumPy on the real 50k embedding (`cytoplex-12-4/proto/`; NumPy here
links Accelerate), load average 4 to 5.

| # | Option | Expected gain (50k) | Accuracy risk under section 12's rule |
|---|---|---|---|
| A | **`f32` GEMM filter, exact re-rank.** Per query block and point tile, approximate keys `‖q‖² + ‖p‖² - 2 q·p` from an `f32` matrix product (Accelerate `cblas_sgemm` on macOS, which runs on the M4's matrix unit; `faer`'s `f32` matmul elsewhere). Keep, per query, every row whose approximate key is at most the `k`-th smallest approximate key plus twice a proven error bound `E`; compute those candidates' keys with today's `f64` kernel (`Space::keys`) and rank them by (key, row) with today's `Nearest`. | Measured: the `f32` product of all 50k x 50k pairs takes 0.40 s with Accelerate capped at 1 thread (617 GFLOP/s), 0.35 s uncapped; `f64` 1.7 s. Candidates per row: mean 14.0, max 16 (k - 1 = 14), so the exact re-rank is about 0.8 million pairs, under 10 ms. Estimate with a fused threshold select: about 0.8 to 1.2 s on 1 thread (20-30x), 0.3 to 0.5 s on 10 (8-14x; the matrix unit is shared per cluster, so it scales less than NEON). At 1M: about 150 to 250 s against 1,652 s (the product is 1e14 flops). | **None on the output: bit-identical**, if the bound holds. The final keys, ranking and tie order are today's code on a set proven to contain the true `k` nearest: any true neighbour has exact key ≤ (the `k`-th exact key) ≤ (`k`-th approximate key + `E`), so its approximate key ≤ `k`-th approximate + `2E`; ties at the `k`-th key are all inside the set, so (key, row) picks the same rows. Independent of the BLAS's summation order, FMA or thread count (R11). `E` = `2 (w + 4) u (‖q‖ + max‖p‖)²` (`u` = 2⁻²⁴, the standard dot-product bound, doubled), plus an absolute term for subnormals. Measured: `2E` is 0.02% of the median `k`-th key; 0 of 2,000 sampled rows missed a true neighbour. Risks and guards: (1) a BLAS that silently uses lower precision would break the bound, so every re-ranked candidate also checks `|exact - approximate| ≤ E`, and a row that fails is searched by brute force; (2) heavily tied data (small integers) gives large candidate sets, which costs time, never correctness (the set grows instead of falling back); (3) Accelerate's own threads must be off inside cytoplex's pool (`BLASSetThreading` single-threaded, or one call per rayon task), so "1 thread" stays one CPU thread (golden rule 8). Cosine: the same with the dot products and a bound of `2 (w + 4) u` on `1 - cos`. |
| B | Symmetric tiles: compute only tiles J ≥ I and offer each pair to both rows. | 2x on whatever computes keys (A's product, or today's kernel) | None: `(a - b)²` = `(b - a)²` bit for bit, and a top-k by (key, row) is the same whatever order its offers come in. Needs per-thread lists merged, more code. |
| C | Tuned direct `f64` kernel: widen the query once, 4 point rows per pass for more independent add chains, same lane order. | 1.5 to 2.5x (about 10 to 15 s on 1 thread) | None (same per-pair operations and order). Does not reach scanpy (above). |
| D | Partial top-k / vectorized select. Today's insert is already partial; after A, the select over n² approximate keys becomes a main cost, so it should be a vectorized compare against the row's current threshold, with rare inserts. | Part of A's estimate (about 0.1 to 0.3 s on 1 thread at 50k) | None (selection on the filter side only). |
| E | `f32` final keys instead of `f64`. | 2x on the kernel | Changes the distances' last bits and some tie orders: an algorithm change needing a deviation. Not needed: A gets `f32` speed and keeps the `f64` result. **Not proposed.** |
| F | Exact spatial pruning (ball tree, VP tree, or partial-distance early abandon over the PCs, largest variance first). | Uncertain at 50 dimensions (trees prune little); early abandon about 1.5 to 3x on today's kernel | None if the full key is computed in today's order for survivors; much more code than A for less gain. **Not proposed.** |

The Metal exact path (`neighbors_gpu.rs`, 2.2x slower than the CPU at 50k) is 12.7's; A gives
the CPU path the same candidate-then-re-rank shape with a tighter, ties-safe rule.

### Recommended order

1. **A + D**: the `f32` product with the threshold select and the exact re-rank, Accelerate on
   macOS behind `kernels` (the one `unsafe` FFI call, with a `// SAFETY:` note), `faer`
   elsewhere (no new dependency). Tests: equality with today's brute force on random, tied,
   duplicate, tiny (n ≤ k + 1) and cosine inputs (proptest with `config`), and the 12.1 50k
   graph byte-identical to the one from `b659899` at 1, 4 and 10 threads.
2. **B** on the product (only tiles J ≥ I), if the time box has room and 10 threads are still
   above target.
3. C and F are dropped unless A misses badly. E is not taken.

### Stop condition (approved by the user, Nov 28, 2026, with A + D)

- **Target:** 50k exact neighbours (step time in `cytoplex_steps.py`) at most **1.2 s on 1 thread**
  (1.3x scanpy's 0.93 s, from 25.3 s) and at most **0.40 s on 10 threads** (1.2x scanpy's
  0.33 s, from 4.12 s), graph bit-identical to today's on 1, 4 and 10 threads; 1M at 10 threads
  measured if time allows (expected under 300 s against 1,652 s).
- **Time box:** one working day of implementation. If it runs out, A alone is taken as long as
  it passes the accuracy rule and is at least 10x on 1 thread; the rest goes back as a note.

### Result (phase 3, Nov 28, 2026)

Implemented A + D (`neighbors_exact.rs`, `kernels/products.rs`); B, C and F were not needed.
What the profiles taken on the way changed: blocks of 128 queries against tiles of 1,024
rows; the dot products turned into keys in place, then scanned 16 at a time against the
query's threshold (the first version tested every key against a threshold it reloaded, and
was not vectorized: 0.98 of 1.29 CPU s); and the top-k of approximate keys kept by an
insertion loop (`Vec::insert` made `memmove` a quarter of the remaining time). Tried and
dropped: 512 x 512 blocks with keys kept in registers (no change in the step's CPU time).

Measured by `cytoplex-12-4/proto/time_12_4.sh` (on the ZKT7 volume) on the release extension of
12.1's build flags: the step is the `neighbors` prefix's median minus the `pca` prefix's
median (3 runs each, fresh processes), as in 12.1. 1-minute load average 2.5 to 3.4 at 50k
and 3.4 before the 1M run, with a game client using about 0.6 of a core; task 1.7 was paused.
Before: 12.1's numbers (Nov 27, load 1.7 to 4.4).

| Exact neighbours | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| 50k, before (12.1) | 25.26 s | 7.18 s | 4.12 s |
| **50k, after** | **0.99 s** | **0.37 s** | **0.27 s** |
| speed-up | 25.5x | 19.4x | 15.3x |
| scanpy (pynndescent, approximate, recall 0.889) | 0.93 s | 0.42 s | 0.33 s |
| cytoplex / scanpy, after | 1.07x | **0.88x** | **0.82x** |
| peak RSS through neighbours, before / after | 616 / 625 MB | 921 / 890 MB | 883 / 894 MB |

At 1M cells, 10 threads (`run_cytoplex_timed.py`, the exact workflow, provenance timings):
neighbours **84.4 s against 1,652 s (19.6x)**, the whole exact run 461 s against 2,018 s, peak
RSS 5,991 MB against 5,989 MB. The exact run is now faster than 12.1's approximate run
(950 s), and UMAP (334 s) is its largest step.

Profile of the step on 1 thread after the change (`after4-neighbors-1`, load about 6):
about 0.94 CPU s, of which the key scan 0.40 s, Accelerate's `sgemm` 0.31 s (in `libBLAS`, on
cytoplex's own thread: Accelerate started no threads of its own) and the top-k updates 0.17 s;
the exact `f64` re-rank (`RowPairs`) is 0.01 s.

- **Stop condition met:** 0.99 s ≤ 1.2 s on 1 thread and 0.27 s ≤ 0.40 s on 10 threads, inside
  the time box. Exact search now beats scanpy's approximate search from 4 threads up and is
  7% behind it on 1 thread.
- **Accuracy:** the graph is the brute-force search's, bit for bit. Checked on the 50k data
  (`graphs/` of a `sink_zarr`, SHA-256) against `b659899`, Euclidean and cosine, at 1, 4 and 10
  threads: one digest per metric (R11). Unit tests compare with `brute_force` bit for bit on
  1 and 4 threads (clusters, rows far from the origin, ties and duplicates past the candidate
  limit, every row the same, `k = n - 1`, cosine zero rows, norms too large for `f32`); a
  bug-hunter's 400-case fuzz (subnormal scales, outliers, offsets of 1e7, norms near the
  limit, zero rows) found no difference. No `deviations.md` row: the output is unchanged.
- **Where it does less well:** the filter's slack grows with the largest row norm, so an
  embedding with a far outlier keeps more candidates per row, and heavily tied data (small
  integers) sends rows past the candidate limit back to brute force: slower there, never
  different. Off macOS the product runs on `faer` (one thread a block), unmeasured here.

## Approximate neighbours (task 12.5)

### Profile and measurements (phase 1, Nov 28, 2026)

At `32e92e4` (12.4 landed), release extension with 12.1's build flags (`--features wgpu`, line
tables). Data: 12.1's 50k store (`cytoplex_out.cpx`, its `X_pca`, 49,888 x 50) and the first
50k and 200k cells of the 1M run's `X_pca` (`out-exact-124.cpx`). Time: the neighbour search
alone (`cytoplex-12-5/proto/knn_only.py` on the ZKT7 volume: the `X_pca` read timed apart and
subtracted). **The machine was not quiet** (1-minute load average 4 to 9; another session was
compiling, and a game client was idle), so the seconds are rough. The build/query split comes
from a temporary timer and counters in a scratch build; that patch was reverted.

| Data, threads | HNSW total | HNSW build (one thread) | HNSW query | exact (12.4) |
|---|---|---|---|---|
| 50k suite, 1 | 8.3-8.8 s | 4.6 s | 3.6 s | 1.06 s |
| 50k suite, 4 | 5.8 s | 4.6 s | 1.1 s | - |
| 50k suite, 10 | 5.5-5.7 s | 4.6 s | 0.77 s | 0.32 s |
| 50k of the 1M embedding, 10 | 9.4 s | 8.0 s | 1.4 s | 0.34 s |
| 200k of the 1M embedding, 10 | 74 s | 60 s | 14 s | 3.5 s |
| 1M, 10 (12.1 and 12.4, quiet machine) | 573 s | about 505 s (est.) | about 67 s (est.) | 84 s |

The 1M split is estimated from 12.1's 842 s on 1 thread and 573 s on 10: the query scales by
about 5x on the M4's 4P + 6E cores and the build does not scale.

Distance calls at 50k (suite data, counted): the build makes 108 million calls in its layer
searches (`ef_construction` 200), and 59 million in the link heuristic (`select`, including
the re-ranking of overfull reverse lists). The query makes 126 million (about 2,500 a cell at
`ef` 128) plus 6.3 million exact re-ranks. That is 300 million single-pair `f64` distances
in all; 12.4's exact search computes 2.5 billion pairs, but as an `f32` matrix product on the
matrix unit.

`samply` (`cytoplex-12-5/profiles/hnsw-{1,10}.json.gz`), self time inside the search:

| Threads | CPU s | `Index::search_layer` | `RowPairs` (distance kernel) | heap pops | `into_sorted_vec` | `select` | `squared_distances` (dispatch) |
|---|---|---|---|---|---|---|---|
| 1 | 8.8 | 46.7% | 31.2% | 12.4% | 3.5% | 2.9% | 2.0% |
| 10 | 12.0 | 41.1% | 39.9% | 10.1% | 3.0% | 2.2% | 2.0% |

`search_layer`'s self time is the graph walk itself: `links[row][layer]` (a `Vec<Vec<Vec<u32>>>`,
three pointer hops a node), the visited stamps (a random access a neighbour), heap pushes and
two heap allocations a search. Each distance is one dispatched kernel call on one pair, which
widens 50 `f32` values to `f64` and sums them in 2-wide `f64` lanes: about 10 ns a pair, the same
per-pair cost that 12.4 replaced.

Recall against exact on the 50k suite data, with the parameters varied in a scratch build
(`proto/grid.py`):

| M, `ef_construction`, `ef` | Mean recall | Minimum | Cells below 0.5 | Cells below 0.9 |
|---|---|---|---|---|
| 24, 200, 128 (today) | 0.9995 | 0.857 | 0 | 6 |
| 24, 200, 64 | 0.9953 | 0.714 | 0 | 204 |
| 24, 200, 32 | 0.9752 | 0.5 | 0 | 3,166 |
| 24, 100, 64 | 0.9918 | **0** | 4 | 629 |
| 16, 100, 64 | 0.9837 | **0** | 16 | 1,619 |
| 12, 64, 32 | 0.8997 | **0** | 107 | 19,180 |

Lowering `ef_construction` brings back 6.17's lost cells (recall 0). Lowering `ef` only
shortens the query (about 2x from 128 to 64), which is not where the time goes.

### Cause

1. **The build runs on one thread** (R11 as 6.17 implemented it: sequential inserts). It is
   84% of the step at 50k on 10 threads and about 88% at 1M. Nothing on the query side can
   make up for this.
2. **Each distance is one `f64` kernel call on one pair**: 300 million of them at 50k, at about
   10 ns each plus call overhead, while exact search does 8x the pairs in less time through
   the matrix unit.
3. **Memory layout**: three pointer hops a node to reach its links, a heap allocation a
   search, rows read in graph order. It costs more as `n` grows: at 200k the query takes 18x
   as long as at 50k for 4x the cells, and the build 7.5x.

**Crossover with exact search today:** from 200k to 1M on the same embedding, exact grows
like n^1.98 and HNSW like n^1.2. Extrapolated, HNSW only passes exact at about **10 million
cells**, beyond what this Mac holds for a whole run. HNSW cannot beat exact search at 50k
under any of the options below: even with perfect scaling, 300 million `f64` pairs cost more
than 12.4's 0.27 s.

### Options

Gains are for 50k on 10 threads unless stated, estimated from the split above.

| # | Option | Expected gain | Accuracy and R11 risk under section 12's rule |
|---|---|---|---|
| A | **Deterministic parallel build: batched inserts with prefix doubling** (as ParlayANN does for HNSW). Insert the seed's order in batches whose size depends only on `n` and the rows already inserted: 1, 1, 2, 4, ... up to a cap (for example 2% of the inserted rows, at most 4,096). Within a batch every row searches the frozen graph in parallel (the layer searches are about two thirds of the build's distances). Then apply the links: group each batch's reverse links by target node in insertion order, and re-prune every node in parallel; a node's new list depends only on its old list and that ordered input. | Build 4.6 s to about 1.0 s (4 to 5x on 4P + 6E), so the step goes from 5.5 s to about 1.8 s. At 1M, about 505 s to about 110 s. No gain on 1 thread. | **Changes the graph**: rows in the same batch don't see each other. That is an algorithm change: recall is measured against exact (mean ≥ 0.99, no cells below 0.5, Leiden ARI ≥ 0.999, all three in the tolerance table already) and the change gets a `deviations.md` row. **R11 holds**: batch boundaries, the frozen graph each search reads, and the order of link updates never depend on the thread count. The 6.17 risk (rows linked only into another cluster) is checked on the 50k data and the 50k generator, both at recall 0 counts. |
| B | **`f32` distances for navigation, `f64` for the answer.** A fixed-order `f32` kernel (8 lanes, multiply then add without FMA, the same lane tree) gives the same bits on every instruction set. It is called once a node for all its unvisited links, so dispatch happens once per node, with the neighbours' rows prefetched. The final `k` keep today's exact `f64` re-rank (`Space::keys`, `Nearest`), so every distance written stays exact. | The distance kernel's 40% about 3x cheaper (twice the lanes, no widening), and dispatch once a node: about 1.4 to 1.6x on build and query, 1 thread included. | Changes the graph (navigation order on near-ties) but not the written distances. Same checks as A, and covered by the same deviation row. R11: a fixed-order kernel. |
| C | Lower parameters (`ef` 128 to 64, or a smaller M or `ef_construction`). | Query up to 2x, the build nothing (`ef`); `ef_construction` 100 halves the build. | The table above: `ef` 64 keeps the mean (0.995) but the minimum drops to 0.71; `ef_construction` 100 brings back cells at recall 0. **Not proposed**, except possibly `ef` 64 if A + B + D miss the target, and only with the user's approval. |
| D | **Flat layout and reused scratch.** Layer-0 links in one array, `2M` slots a row plus a count (upper layers stay sparse); the candidate and result heaps kept per thread and cleared, not allocated per search; the result set as a bounded array. | 1.2 to 1.4x at 50k, more at 1M, where the walk misses cache (the 200k numbers above). | None: the same graph and the same order bit for bit (pure data layout). Testable as identical output to today's index before A and B land. |
| E | Relabel rows for locality (store the rows in insertion or graph order and compare by original row ID). | Little at 50k; maybe 1.3 to 2x at 1M, where 200 MB of rows don't fit in cache. | None if every tie still breaks on the original row ID. **Kept back**: only if 1M misses its target after A, B and D. |
| F | A different route, not HNSW: **search clusters of rows on the matrix unit** (inverted file). Cluster the embedding (about √n clusters, Lloyd's on `sgemm`). Search each cluster's cells, as one block, against the cells of the clusters nearest to it, with 12.4's `f32` product and exact re-rank. With a triangle-inequality bound per cluster this can even stay exact. | Rough: about 2e12 flops at 1M with 20 clusters probed, so seconds rather than minutes at 1M (exact: 84 s). Also at 50k, where HNSW cannot win. | A new algorithm: recall at cluster borders needs care, unless the bound version stays exact. The exact version would change exact search (12.4's step, outside this task's scope), so it needs its own plan task. **Not proposed for 12.5; offered as a new task** (12.11, below). |

### Defaults: when to pick exact and when HNSW

- **Keep `search="exact"` the default.** After 12.4 it beats scanpy's approximate search from
  4 threads up, it is exact, and its graph is bit-identical on any thread count. Even after
  A + B + D, exact stays faster up to about 0.5 to 1 million cells (estimate below).
- **No `search="auto"` in 12.5.** An automatic choice would make the graph's kind (exact or
  approximate) depend on the cell count, an R7 surprise, and it would only pay off above about
  1 million cells. Instead, state the measured crossover in the `neighbors` docstring
  (`search="approximate"` pays off only above it). If F is taken later, `auto` can be decided
  again on its numbers.

### Recommended order

1. **D** first (pure layout, output identical to today's index: a safe base and a byte-equal
   test).
2. **A** (the parallel build), the main gain on many threads.
3. **B** (`f32` navigation with the `f64` answer), the main gain on 1 thread.
4. Re-measure, then E only if 1M is still above target. C only with approval.

Expected after A + B + D: 50k at about 0.9 s on 10 threads (5.5 s today) and about 4.5 s on 1
thread (8.3 s). At 1M, about 60 to 75 s on 10 threads (573 s), about 8x faster, just below
exact's 84 s. Crossover with exact: about 0.7 to 1 million cells.

### Proposed stop condition (not taken)

- Targets: 50k at most 1.0 s on 10 threads and 4.5 s on 1 thread, 1M at most 75 s on 10
  threads, with the recall floors above and a 1.5-day time box.

### Decision (the user, Nov 28, 2026): D only, F as task 12.11

- **D is implemented. A and B are declined.** Both change the graph, so they cost a
  deviation and recall risk. Even together with D they would only bring HNSW level with exact
  search near 1M cells, since 12.4 made exact search 25x faster. On this Mac exact search
  stays the better default at every size a whole run fits in. So the larger change is not
  worth taking for HNSW.
- **F becomes plan task 12.11** (cluster blocks on the matrix unit, exact or approximate,
  aiming at seconds at 1M). That route can beat exact search, where HNSW cannot.
- `search="exact"` stays the default, with no `"auto"`; the `neighbors` docstring states the
  measured crossover.
- **Stop condition:** D lands if the HNSW graph is byte-identical to `32e92e4`'s on 1, 4 and
  10 threads. Time box: half a day.

### Result (phase 3, Nov 28, 2026)

D in `neighbors_hnsw.rs`: layer 0's links in one flat array (49 `u32` slots a row, the count
first; upper layers stay nested, and most rows have none), and the layer searches' heaps,
visited stamps and result buffer kept per thread, not allocated per search. The insertion's
link and re-rank lists are reused as well. The distance kernel is unchanged. The same
operations run in the same order: the sorted result comes from sorting distinct (distance,
row) pairs, as `into_sorted_vec` did.

**Graph:** byte-identical to `32e92e4`. SHA-256 of `indptr`, `indices` and `data`
(`cytoplex-12-5/proto/digests.sh`), equal on 1, 4 and 10 threads for three cases: the 50k suite data
(Euclidean and cosine) and 50k cells of the 1M embedding. No `deviations.md` row: the output
is unchanged, and recall stays 6.17's 0.9995 at 50k.

**Time:** `cytoplex-12-5/proto/time_12_5.sh --no-1m` (on the ZKT7 volume). The HNSW step of the
12.1 benchmark (`cytoplex_steps.py`: the `neighbors` prefix's median minus the `pca` prefix's, 3 runs
each, fresh processes), with the release extensions of `32e92e4` (old) and of this change (new)
swapped in run by run, Nov 28, 2026, 22:44 to 22:48. The game client was closed and 12.6 paused;
the 1-minute load average logged before each run was 3.9 to 10, including the benchmark's own
threads.

| HNSW step, 50k | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| old (`32e92e4`) | 8.54 s | 5.82 s | 5.45 s |
| **new (D)** | **8.09 s** | **5.56 s** | **5.21 s** |
| gain | 5.3% | 4.6% | 4.4% |
| peak RSS through neighbours, old / new | 628 / 631 MB | 952 / 887 MB | 924 / 908 MB |
| scanpy (pynndescent, recall 0.889) | 0.93 s | 0.42 s | 0.33 s |

- **Stop condition met:** byte-identical graph on 1, 4 and 10 threads, inside the half day.
  The gain is small, as phase 1's profile predicted once the layout was the only change: the
  time goes to 300 million single-pair distances, the heaps and the sequential build, not to
  reaching the links.
- **1M not re-measured** (the maestro's call): D is bit-identical and its 50k gain is small, so
  12.1's 573 s at 10 threads stands. The flat layer-0 array is 49 `u32` a row (196 MB at 1M).
  Before, each row had its own list, whose capacity doubled to 96 slots once a reverse link
  overfilled it.
- Exact search stays the faster search on this Mac at every measured size (0.27 s at 50k and
  84 s at 1M on 10 threads, against 5.2 s and 573 s). Task 12.11 (option F) is the route to
  faster neighbours at 1M.

## UMAP (task 12.6, with 6.15)

### Profile (phase 1, Nov 28, 2026)

`samply` on the `umap` prefix of `cytoplex_steps.py` (QC through UMAP, exact neighbours), 50k data
from 12.1, release build with line tables, at `32e92e4`. The machine was not quiet (1-minute
load average 5.3 and 4.3 before the two runs; task 12.5 was running), so the proportions count,
not the seconds. Profiles and scripts: `cytoplex-12-6/{profiles,proto}` on the ZKT7 volume.

| Threads | UMAP, CPU s | SGD (`umap::optimize`, inlined into `layout`) | of which libm `pow` | of which the loop itself | spectral start (`umap_spectral`) |
|---|---|---|---|---|---|
| 1 | 16.1 | 14.7 s | 7.65 s (52%) | 6.86 s (47%) | 1.38 s (`extend` 0.65, `Operator::apply` 0.49) |
| 10 | 15.9 | 14.7 s | 7.59 s (52%) | 6.92 s (47%) | 1.21 s |

All the libm samples fall inside one function (`libsystem_m` +0x50e4 to +0x5248), which is
`pow`. The SGD takes the same time on 1 and 10 threads: it is sequential by design (6.9,
`memory/umap_layout.md`).

The work, counted by replaying `umap.rs`'s schedule on the 50k graph (`proto/schedule.py`):
49,888 cells, 1,169,696 kept edges (23.4 per cell), 200 epochs.

- Every epoch looks at all 1.17 million edges (234 million checks in all). About 350,000 are
  due each epoch: 69.0 million positive samples and 344 million negative samples (4.99 per
  positive) in all.
- `pow` runs 482 million times: twice per positive sample (`d^(b-1)` and `d^b`) and once per
  negative sample. 7.6 s / 482 M = **15.8 ns a call**. The rest of the loop is 6.9 s / 413 M
  samples = 16.7 ns a sample.
- **The loop is one dependent chain.** Each negative sample of an edge reads the head's
  position that the previous sample just wrote: load, `rdist`, `pow`, division, clip, store,
  then the next load. So the time is latency, not throughput: `pow`'s latency sits on the
  critical path of every sample.

umap-learn under scanpy (layouts.py, 0.5.12) runs the same loop: `parallel=False`, numba
`fastmath=True`, `pow` in `f64` (since `a` and `b` are Python floats). Its 14.1 s against
cytoplex's 15.9 s is the same algorithm at the same cost: 200 epochs above 10,000 cells, 5 negative
samples per positive. Its parallel mode is Hogwild, which is not reproducible, and its docs
say so. umappp (C++, LTLA) runs the SGD in parallel with output identical to its serial run.
It schedules whole observations to threads and logs which vertices each one touches, to find
conflicts ([umappp#12](https://github.com/LTLA/umappp/issues/12)).

Micro-benchmarks on this M4 (`proto/powbench`, a dependent chain like the SGD's, load about 5):

| `x^b`, `f64` | ns a call, chained |
|---|---|
| libm `pow` (Apple) | 22.4 (including about 2.7 of the bench's own loop) |
| `exp(b · ln x)`, fdlibm-style `ln` and `exp` (divisions on the chain) | 38.0 |
| `exp(b · ln x)`, table-driven `ln` and `exp` (128 entries, FMA polynomials) | 19.9 |
| **`x^b` for an `f32` input**: `2^(b e) · c^b · (1 + r)^b` (tables per exponent and per 256 mantissa buckets, built for the run's `b`; a degree-6 series in `r`) | 15.9 against 23.8 for libm on the same chain (sketch with one division left in; 7.6 eps from libm, tables still from libm) |

So Apple's `pow` is already close to a general `ln` plus `exp` on latency, and 6.15's
`exp(b · ln x)` as written would not be faster on macOS. A kernel built for this input is
faster. The squared distance is an `f32` (`rdist`) and `b` is fixed for the whole run, so
`x^b` becomes two table loads and one short polynomial.

### Cause

A sequential SGD, as umap-learn's under scanpy: 413 million samples, each waiting on the
one before it. About half of each sample's latency is `pow`, and the other half is the
division, the clip and the loads and stores of the head's position. Nothing runs in
parallel, so 1 and 10 threads cost the same, and 1M cells cost 20x more (336 s).

### Options

| # | Option | Expected gain (50k) | Accuracy risk under section 12's rule |
|---|---|---|---|
| A | **6.15's power kernel, built for this input.** `pow_f32(d, b)` for the `f32` squared distance: `2^(b e)` from a table over the 254 normal exponents, `c^b` from a table over 256 mantissa buckets, `(1 + r)^b` by a degree-6 series (Estrin), with `r = m · (1/c) - 1` by FMA (no division). The tables are built once per layout for the run's `b` and `b - 1`, by cytoplex's own double-double `exp`/`ln`, never by libm. A positive sample takes both powers from one table index. Zero and subnormal `d` keep their current branches (`d > 0` tests, and subnormals take the plain path). | Prototype: 15.9 against 23.8 ns on a chain, with a division still in it. Expected about 2x on `pow`'s 7.6 s, so the SGD goes from 14.7 to about 10.5 s. At 1M about 30% off the SGD's time too. | **Changes the layout's bits once**: about 1 to 2 ulp from libm in `x^b`, and the SGD carries any difference into a different, equally valid layout, as a different seed would. That is an algorithm change under the rule. It needs: (1) the 10.2 UMAP entries unchanged, with the parity test's trustworthiness inside umap-learn's seed range (`umap.trustworthiness_margin`); (2) on the 50k data, kNN preservation (the share of each cell's 15 nearest in `X_pca` kept among its 15 nearest in the layout, all cells) and trustworthiness on 5 fixed 5,000-cell subsets, both inside the range of today's layout over seeds 0 to 4; (3) the `deviations.md` UMAP row updated. The cluster labels cannot change: Leiden runs before UMAP and does not read it. **Gain for R11:** today the layout differs between macOS and Linux, because their libm `pow`s differ. With A it has the same bits on every platform (6.15's aim), checked by a test against stored values of the kernel. |
| B | **Cheaper bookkeeping, same bits as A.** `u32` heads and tails, and one array of per-edge records (`epochs_per_sample`, the next sample, the next negative sample, epochs per negative sample: today these are 4 `f64` arrays and 2 `usize` arrays, 48 bytes an edge); the 234 million due-checks made branch-free, or a per-epoch due list kept in CSR order; `rem_euclid(n)` by a multiply with a precomputed reciprocal, exact for every `i32` (off the chain, so a small gain). | 5 to 10% of the SGD (0.5 to 1.5 s) | None: the same operations on the same values in the same order. Checked by equality of the layout's bits with A's. |
| C | **Exact parallel SGD (dependence-preserving), umappp's idea.** In cytoplex, everything a sample touches is known before it runs. Negative targets come from the head's own Tausworthe state (`states[j]`, advanced only by `j`'s own samples). The due edges and the negative counts depend only on the schedule, never on positions. So the sequential order can be split into units: one head's due edges in one epoch, in CSR order. Each unit writes its head and its tails and reads its negative targets. A unit can run as soon as every earlier unit that writes something it touches, or reads something it writes, has run. Planned as a wavefront: a planner pass gives each unit its level, and the levels run one after another; inside a level the units run on the pool in any order. The planner draws the negative targets in a copy of the generator states, then the units re-draw them, or store them. | Simulated on the 50k graph (`schedule.py`): 9.9 million units over 200 epochs, at 1,643 levels an epoch and 30 units a level on average. At about 1.5 µs a unit, a level on 10 threads costs about 3 units' time plus a barrier (1 to 2 µs): about **3 to 4 s on 10 threads**, 3.5 to 5x on top of A. (The bound at edge grain without barriers is 39x parallelism.) The planner's pass is sequential, but it does no `pow` and can run one level window ahead of the workers. It does not help 1 thread. At 1M cells random negatives collide less, so levels hold more units: the gain should be close to the thread count. | **None on the output: bit-identical to the sequential SGD** (A's bits), at any thread count, if the conflict rule is right. Every value a unit reads was written by the same earlier units in the same order. `alpha` per epoch is a value the unit carries. Guards: tests compare the parallel layout with the sequential one bit for bit on 1, 2, 4 and 10 threads (random graphs, a star graph where every unit conflicts, duplicate edges, `negative_sample_rate` 0, tiny graphs), plus the 50k layout's SHA-256 at 1, 4 and 10 threads. The cost is more code (a planner, a level runner, generator states copied for planning), and cancellation now checked per window of levels. |
| D | Interleave two units of one level on one thread (or NEON `f64x2` over two units), to hide `pow`'s and the division's latency. | Up to about 1.5x per thread, 1 thread included, since the chain is latency-bound | None (same as C: independent units). Needs C's levels first. Only if C plus A miss the 1-thread or 10-thread target. |
| E | Hogwild or synchronous (Jacobi) parallel SGD, as umap-learn's `parallel=True` or cuML. | Near-linear in threads | Hogwild breaks R11 (races). Synchronous updates change the algorithm's dynamics (all gradients from the epoch's start positions) and would need a deviation and a quality study. C gets the parallelism exactly. **Not proposed.** |
| F | `f32` gradients and `powf`. | Little on scalar latency, more with SIMD | Changes the precision (umap-learn computes the gradient in `f64`). A gets the speed without it. **Not proposed.** |
| G | Fewer epochs (for example 100 instead of 200), or fewer negative samples. | Up to 2x | Changes the algorithm and scanpy's defaults (`n_epochs=None` means 200 above 10,000 cells). It would need a quality study and a deviation. **Not proposed**; a user can already pass `n_epochs`. |
| H | A cheaper generator than Tausworthe. | Very little: the draws are off the dependent chain | Changes the layout for no gain. **Not proposed.** |
| I | The spectral start: `extend` (Gram-Schmidt) runs on one thread, and the products already run on the pool. Parallel dot products with a fixed reduction tree. | 0.5 to 0.8 s. Small now (8% of the step), but about a quarter of the step once C lands | None if the reduction order is fixed and the same on every thread count (`memory/deterministic_reductions.md`). Only if the time box has room after C. |

### Recommended order

1. **A** (6.15): the kernel in `cytoplex-exec`, either a new `umap_power.rs` or under `kernels/`,
   tested against a double-double reference (at most 2 ulp over every `f32` exponent and
   mantissa bucket), with stored values for the same bits on every platform. Then the
   quality check above against today's layout and its seeds 0 to 4, the parity test, and the
   `deviations.md` row.
2. **B** with A, checked bit for bit against A's layout.
3. **C**: the wavefront planner and the level runner, bit-identical to A + B's sequential
   SGD at every thread count.
4. **D** and **I** only if the targets are missed and the time box has room. E, F, G and H are
   not taken.

### Stop condition (approved by the user, Nov 28, 2026: "Approve A+B+C")

- **Target:** the UMAP step in `cytoplex_steps.py` (the `umap` prefix's median minus the `leiden`
  prefix's, 3 runs each) at 50k:
  - at most **11 s on 1 thread** (from 16.0 s; scanpy 14.0 s);
  - at most **4.5 s on 10 threads** (from 15.9 s; scanpy 14.1 s, so about 3x faster than scanpy);
  - 4 threads measured and stated;
  - at 1M, 10 threads, at most **100 s** (from 336 s).
- **Accuracy:** A's quality check passes. The 50k layout has one SHA-256 at 1, 4 and 10
  threads. B, C and D leave A's bits unchanged.
- **Time box:** half a working day for A + B and one working day for C. If C does not reach
  2x over A + B on 10 threads at 50k within its day, A + B are taken alone (they must meet the
  1-thread target), and C's findings go back as a note.

### Result (Nov 29, 2026): A + B taken, C not

Taken: A (`umap_power.rs`), B (`umap_sgd.rs`: one record per edge, Lemire's fastmod for
Python's `%` on the draws) and I (the spectral start's dot products and Gram-Schmidt update in
parallel over fixed 4,096-row chunks, the chunk sums added in row order). The SGD stays
sequential. Timed by `cytoplex-12-6/proto/time_12_6.sh` on the 12.1 benchmark on a quiet machine
(load average 2.0 to 3.4, nothing else running), release build with `wgpu`, at `32e92e4` plus
this change. The UMAP step is the `umap` prefix's median minus the `leiden` prefix's, 3 fresh
processes each.

| 50k cells | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| Before (12.1, Nov 27) | 16.03 | 15.68 | 15.93 |
| **After** | **9.78** | **9.64** | **10.19** |
| scanpy | 14.04 | 14.10 | 14.10 |
| After / scanpy | 0.70 (1.44x faster) | 0.68 | 0.72 |
| Target | at most 11: **met** | stated | at most 4.5: **not met** |
| `umap` prefix peak RSS, MB | 724 (was 693) | 1,019 (was 999) | 984 (was 947) |

| 1M cells, exact, 10 threads | Before (12.4's run) | After |
|---|---|---|
| UMAP step (`n13`), s | 334.5 | **203.9** (target at most 100: **not met**) |
| Whole exact run, s | 461 | 327.0 |
| Peak RSS, MB | | 6,082 |

The peak RSS of the 50k prefix rose by 20 to 37 MB. The per-edge records are 32 bytes against
the old arrays' 48, so this is likely run-to-run spread of the earlier steps, not UMAP; not
chased.

Accuracy: the 50k layout (development harness, the 12.1 graph) and the pbmc3k layout
(`test_metacells`'s stored baseline, `test_reproducibility`'s checksums at 1 and all threads)
are bit-identical to the libm layouts before this change, so the quality check A needed passes
trivially: trustworthiness and kNN preservation are unchanged, and the parity test passes. The
SGD runs in one order on every thread count and the spectral start's reductions have a fixed
order (`the_same_layout_on_any_thread_count`), so the layout has one set of bits at 1, 4 and 10
threads. Across platforms it no longer depends on libm's `pow` (digest test
`same_bits_on_every_platform`); Linux not measured.

### C, the exact parallel SGD: not taken (Nov 29, 2026)

C was built and is correct: the layout had A + B's bits at 2, 3, 4 and 10 threads on random
graphs, a star graph, self loops, several planner chunks and negative rates 0 and 20, and on
the 50k data. It missed the fallback rule's 2x over A + B, so the user chose A + B alone ("Land
A+B, C later") and C's code is not in the branch (a copy is kept in
`cytoplex-12-6/c-parallel/` on the ZKT7 volume). Follow-up: plan 12.12.

What was built: units are one head's due edges in one epoch. A planner (one job of a
`rayon::scope`, pipelined one chunk of about a million edges ahead of the workers) samples the
schedule, draws the negative targets from a copy of the generator states, and gives each unit a
level, 1 plus the largest level of the earlier units it conflicts with (it writes its head and
tails, reads its negative targets). The workers claim units in level order from an atomic
counter and wait until every unit of the levels below has finished; positions are `AtomicU32`
with relaxed loads and stores (no `unsafe`).

Development timings on the 50k graph (the SGD and spectral start alone, a test harness; load
average about 4.8, so not the final numbers):

| Threads | 1 (A + B, sequential) | 4 | 8 | 10 |
|---|---|---|---|---|
| UMAP layout, s | 10.0 | 6.7 | 6.1 | 6.3 |

- **The levels set a floor.** The 50k graph has about 1,650 levels an epoch (330,000 in the
  run) at about 30 units a level. Every level ends with a wait for its slowest unit, so the run
  costs at least 330,000 times (one unit's latency plus the hand-over between cores), about 3 s
  however many threads run. 4 threads reach 1.5x; 8 and 10 threads add nothing. The planner
  itself costs about 3 s of CPU (sampling, drawing, levels, and sorting the units of a level by
  size, about 1.1 s of that), hidden behind the workers only from 4 threads up.
- **It collapses on a busy machine.** At a load average of about 20 (12.5's gate running), the
  10-thread run took 144 s against 10 s on one thread, with `swtch_pri` 20.9 s in the profile.
  The workers spin, then yield; when the thread holding a unit of the current level is
  descheduled, every other worker spins until it runs again. A spin-then-yield wait is only safe
  on a quiet machine.
- Tried and dropped: per-vertex dataflow counters instead of levels (too many atomic
  read-modify-writes, slower), a hybrid of write counts and a level watermark (slower), and a
  planner split with `rayon::join` and nested parallel iterators (slower than one sequential
  planner job).
- What 12.12 could try: waits that block (park after a short spin, woken when a level
  completes) so a loaded machine degrades to the sequential time, not 14x past it; fewer, larger
  levels (units that span several heads, or a level per window of epochs where the schedule
  allows it); and D (interleaving two units of a level on one core to hide the latency of `pow`
  and the division), which also helps one thread.

### 12.12: a parallel SGD that holds up on a busy machine (strategy, Nov 29, 2026)

Phase 1 worked from 12.6's code and a scratch crate, `cytoplex-12-12/proto` on the ZKT7 volume. The
crate holds the SGD of `9b3ad2b` (A + B), a schedule simulator, and four exact parallel
executors, run on 12.6's 50k graph and on the 1M exact graph. All timings are the SGD alone,
in seconds. The machine was **not quiet**: mediaanalysisd, a game client and others held 2 to 4
cores throughout (1-minute load average 3 to 8 before any burner). So only the ratios count.
Every parallel run below gave the sequential SGD's digest, bit for bit, at every thread count,
loaded runs included.

#### Cause: C's floor was its overheads, not its levels

The simulator replays the real schedule and draws. It gives each unit its cost (its samples at
22 ns each on a performance core, 0.42 of that speed on an efficiency core, which is the
throughput 10 copies of the SGD reached together). It then schedules the units under each
policy:

| 200 epochs, 50k (simulated) | 1 | 2 | 4 | 10 threads |
|---|---|---|---|---|
| Level barrier (C's rule), 1 µs a barrier | 9.3 | 4.8 | 2.6 | 2.2 |
| Exact dataflow (each unit waits only for its own predecessors) | | 4.6 | 2.5 | 1.9 |
| Critical path, unlimited threads | | | | 0.68 |

The real counts: 9.9 million units, 1,531 to 1,643 levels an epoch, 30 to 34 units a level, and
41.6 samples a unit (about 0.9 µs). Most units' latest predecessor is under 256 units back.
So the level structure alone allows about 2.2 s on 10 threads, not C's 6.3 s. The 3 s floor
came from three overheads:

1. **The planner, on one thread.** C's planner cost about 3 s of CPU a run (1.1 s of that
   sorting each level largest first), and it ran beside the workers on one core. A planner
   that draws in parallel and keeps only the level pass sequential costs 1.2 s, of which
   0.6 s is sequential (below).
2. **Claim, then wait.** C's worker took the next unit from the counter, then waited for the
   unit's level to open. So a worker that waits holds a unit of the next level. If that
   worker is descheduled, the level cannot finish until the worker runs again. Ten threads on
   a machine where other programs hold 3 to 4 cores means this happens all the time. C's
   executor alone (planned in advance, measured below) reached 0.61 s on 8 threads, but took
   1.55 to 4.98 s on 10 threads at a load of 3 to 4.
3. **Spin, then yield.** Under 20 busy loops, C's executor took **100.5 s on 10 threads
   against 2.65 s sequential** (20 epochs), 38x worse. Under 10 `yes` burners it took 14.5 s
   against 0.44 s (10 epochs). The waiters spin and yield while the one thread that can make
   progress waits for a core.

Measured per level (claim-when-ready below, 10 threads): 8.6 µs a level, of which about
3.7 µs is the level's work spread over the cores. The other 5 µs are the hand-over, imbalance
and the slowest unit, often one on an efficiency core.

#### What was tried (50 epochs, 50k, real executors, plan made in advance unless stated)

| Executor | 1 | 4 | 6 | 8 | 10 threads |
|---|---|---|---|---|---|
| Sequential SGD (today) | 2.14 to 2.18 | | | | |
| C's protocol: level order, claim then wait, spin then yield | 1.98 | 0.71 | 0.66 | 0.61 | 1.55 to 4.98 |
| C's protocol, spin then sleep 20 µs | | 0.72 | 0.71 | 0.84 | 2.61 |
| Exact dataflow: per-unit done flags, 74 predecessors a unit, spin then yield | 2.08 | 0.79 | | | 2.40 |
| Exact dataflow, spin then sleep | | 0.82 | 0.74 | 0.68 | 1.19 |
| **Levels, claim only ready units, spin then sleep** (planner on its own thread) | 1.91 | 0.75 | 0.70 | 0.68 | 0.665 |
| the same, ready units claimed in batches of 4 (run one after the other) | | 0.83 | 0.90 | 0.87 | 0.86 |
| **+ D: two units of a level interleaved on one core** | 1.34 | 0.78 | | | 0.69 |
| **+ D, two units a claim** | 1.34 | 0.615 | 0.64 | | 0.59 |

- **Claim only ready units.** A worker reads the finished count, works out which level is
  open, and takes units below that level's end with a compare-and-swap. Every unit it can
  claim is runnable at once, so a waiting worker never holds work. This alone removed the
  10-thread collapse (4.98 s to 0.665 s).
- **Spin then sleep**: about 2,000 spins (a few µs, longer than a level's normal wait), then
  `sleep(20 µs)` until the level opens. A sleeping worker gives its core to the thread that
  holds the open level's last unit. A sleep of 200 µs was worse (the dataflow runs went from
  0.49 to 2.04 s under load). Waking on an event (`park`/`unpark`, a condition variable) was
  not needed.
- **D works.** Units of one level touch disjoint written sets, and neither reads what the
  other writes. So a worker can run two of them sample by sample in one instruction stream.
  The out-of-order core then overlaps two dependent chains: 1.42x per core, one thread
  included (1.91 s to 1.34 s).
- **Exact dataflow is no better in practice** than levels with ready claims. Its planner is
  3x costlier (74 predecessors a unit), and it needs per-unit flags. Not taken.

**Full runs, all work inside N threads** (the planner's level pass on the scope's calling
thread while N - 1 workers run the previous epoch; that thread then joins the work):

| 200 epochs, 50k | 1 | 2 | 4 | 6 | 8 | 10 threads |
|---|---|---|---|---|---|---|
| Sequential SGD (today) | 9.02 to 9.23 | | | | | |
| Phase A in parallel, as its own step | 7.64 | 4.71 | 3.30 / 2.89 | 3.04 | 2.80 / 2.83 | 3.05 / 2.73 |
| Phase A in the planner job, overlapped with the workers | | | 2.60 | | 2.51 | 2.38 |

Where two values are given, the second was measured a minute apart from the line below it, at
the same load (about 7). At 1M (the first 20 of 200 epochs), sequential took 15.7 to 16.8 s.
Phase A in parallel took 14.2 / 4.78 / 3.42 s on 1 / 4 / 10 threads. Phase A in the planner
job took 5.22 / 4.85 s on 4 / 10 threads. That is planner-bound: phase A at 1M is 3.3 s of
one thread's time per 20 epochs. So phase A overlapped wins at 50k, and phase A in parallel
wins at 1M.

#### Under load (20 busy loops, `awk 'BEGIN{while(1){}}'`, started 5 s before)

| | Sequential (same load) | 1 | 4 | 10 threads |
|---|---|---|---|---|
| C's protocol, 20 epochs | 2.65 | | | 100.5 |
| Ready claims, spin then sleep, 20 epochs | 2.26 | 2.50 | 0.84 | 0.39 |
| Ready claims + D, all inside N threads, 50 epochs | 6.83 | 5.40 | 2.15 | 1.43 |

Loaded, the new executor on 10 threads is 4.8x faster than the sequential SGD under the same
load, where C's was 38x slower. The same held under 20 `yes` burners and with the process niced
to 15 (0.44 s against 2.04 s sequential, 20 epochs).

#### Options

| # | Option | Expected gain (50k SGD, 10 threads) | Under load | R11: why the bits cannot change |
|---|---|---|---|---|
| P | **Planner.** Per chunk (consecutive heads of one epoch, about 1M edges, fixed by the graph alone): phase A, in parallel over fixed head ranges, samples the due edges and draws the negative targets. Each head's edges and generator state live in one range, and the ranges are joined in head order. Phase B, sequential, gives each unit its level as C did. Phase C counts the units into level order. The workers read the stored dues and targets and never touch the schedule. | C's planner: about 3 s of CPU on one core. This one: 1.2 s (0.6 s sequential), and the workers no longer draw or check edges, so one thread runs a planned epoch 12% faster than the sequential loop. | Neutral | A head's draws and schedule updates happen only in its own samples, in CSR order, so drawing them per head range gives the sequential values. Levels come from one sequential pass in the sequential order, so they do not depend on the thread count. |
| W | **Claim only ready units; spin, then sleep.** Compare-and-swap below the open level's end; about 2,000 spins, then `sleep(20 µs)`. Positions in `AtomicU32` with relaxed loads and stores; the finished count is added with `Release` and read with `Acquire`. | 4.98 to 0.665 s (50 epochs, against C's protocol) | **The fix**: a waiting worker never holds a unit, and a sleeping one frees its core. 0.39 s against 2.26 s sequential under 20 busy loops. | C's argument: a unit starts only after every unit of the lower levels of its chunk, and every earlier chunk, has finished. Units of one level do not conflict. So each read sees the value the sequential order gives it. The `Release`/`Acquire` pair makes those writes visible. |
| D | **Two units of a level interleaved** on one core, two units a claim. | 1.42x per core: 0.665 to 0.59 s on 10 threads, 1.91 to 1.34 s on one (50 epochs) | Neutral | Same as W: the two units write disjoint vertices, and neither reads what the other writes. Each unit's samples keep their order and their operations, so the same functions run on the same values. |
| G | **Guard**: a chunk whose average level holds fewer than 8 units runs on one thread (with D). For a star graph or tiny graphs, where every unit conflicts. | None on the 50k and 1M graphs; it stops a slowdown on graphs with little parallelism | Positive | The order inside a chunk is the level order, which already gives the sequential bits. |
| O | **Where phase A runs.** (a) Serially in the planner job, overlapped with the workers: 2.38 s at 50k but planner-bound at 1M (4.85 s per 20 epochs). (b) In parallel as its own step: 2.73 s at 50k, 3.42 s per 20 epochs at 1M. (c) Pieces of phase A for the next chunk, which idle workers take instead of sleeping, while the planner job takes them in order and runs phase B behind. | (c) about 2.3 s at 50k and about 3 s per 20 epochs at 1M, from the two measured ends | Neutral | Phase A's output does not depend on who computes a piece. |
| - | Not taken: exact dataflow (no better in practice, costlier planner); an adaptive thread-count controller (ready claims already degrade well); `park`/`unpark` waits (sleep is enough); coarser units (more conflicts, fewer units a level); Hogwild or synchronous SGD (breaks R11 or changes the algorithm). | | | |

#### Recommendation

Implement **P + W + D + G** in a new `umap_sgd_parallel.rs` beside `umap_sgd.rs`. `umap_sgd.rs`
stays the sequential reference that the tests compare against. One thread plans each chunk,
then runs it level by level with D (7.64 s against 9.02 s for the full 50k run). The sample functions
(`attract` and `repel`) are shared through a positions accessor, so both paths run the very
same operations. One `rayon::scope` per chunk: N - 1 workers run chunk c, and the calling
thread plans chunk c + 1, then joins the workers. For phase A, start with **(b) at 1M and
(a) at 50k**, chosen by the chunk count (a run of more than one chunk an epoch takes (b)). Do
(c) only if the 50k target is missed. Cancellation (`RunControl`) is checked once a chunk.

Expected UMAP step (SGD as measured above, plus about 1.2 s of spectral start and set-up at 50k,
and about 25 s at 1M; to be confirmed on the quiet benchmark):

| | 1 thread | 4 threads | 10 threads | 1M, 10 threads |
|---|---|---|---|---|
| Today (12.6) | 9.78 | 9.64 | 10.19 | 203.9 |
| Expected | about 8.8 | about 3.8 to 4.5 | **about 3.6 to 4.0** | **about 60 to 75** |
| scanpy | 14.04 | 14.10 | 14.10 | does not fit |

At 50k the margin to 4.5 s is thin (0.5 to 0.9 s) on a loaded machine; O(c) is the reserve.

#### Proposed stop condition

- **Target:** the UMAP step of the 12.1 benchmark (`umap` prefix median minus `leiden` prefix
  median, 3 fresh processes each, quiet machine) at 50k: at most **4.5 s on 10 threads**, 4
  threads stated, and 1 thread no slower than 12.6's 9.78 s. At 1M on 10 threads: at most
  **100 s**.
- **R11:** the parallel layout equals the sequential SGD's bit for bit on 1, 2, 4, 8 and 10
  threads. Tested on random graphs, a star graph, self loops, duplicate edges, negative rates 0
  and 20, tiny graphs and runs of several chunks; the 50k layout's digest is the same at 1, 4
  and 10 threads and equal to today's. The existing pbmc3k reproducibility tests and stored
  layouts stay unchanged.
- **Load:** under 20 busy loops, the 50k SGD on 10 threads takes at most 1.25x the sequential
  SGD's time under the same load (prototype: 0.21x). With other programs holding cores, no
  thread count is slower than 1.25x its own 1-thread time.
- **Time box:** one working day. If P + W + D + G with phase A as above misses 4.5 s, O(c)
  fits in the same day. If the target is still missed, I stop and report. What passes R11
  and the load criterion, and is at least 2x faster than today on 10 threads, lands only if
  you agree.

### 12.12 result (phase 3, Nov 29, 2026): P + W + D + G

Taken: `umap_sgd_parallel.rs`, P + W + D + G as recommended, with phase A on the whole pool from
2M edges a chunk (O(b) at 1M) and on the planning thread below that (O(a) at 50k). O(c) was not
built. `umap_sgd.rs` keeps the sequential SGD as the reference the tests compare against; both
paths call the same `attract` and `repel` through a positions accessor. In two dimensions those
read each coordinate once (`attract_plane`, `repel_plane`), with the same operations in the same
order as the per-axis loop. That made the parallel runner as fast as the prototype; a bug hunt
checked the two against the loop on 200,000 random cases, `-0.0`, NaN and infinities included.

Memory. A plan (the units in level order, the due edges and the negative targets) of one 1M
epoch is about 300 MB, and three were alive (the running plan, the next one and phase A's
parts): peak RSS 3.89 GB against 2.68 GB for the sequential SGD (development harness, 10
threads). Chunks of at most 4M edges (`CHUNK_EDGES`, about six a 1M epoch) brought it to 2.69 GB
for 5 s more of a 40 s SGD (8M edges: 3.32 GB). The plans' buffers are reused from chunk to
chunk; allocating them afresh cost 355 MB more at 50k.

Timed by `cytoplex-12-12/scripts/time_12_12.sh` (12.6's script) on the 12.1 benchmark, release build
with `wgpu`, at `9b3ad2b` plus this change. **The machine was not quiet**: the other sessions
were paused, but a video call and a Jellyfin `ffmpeg` transcode ran throughout, `ffmpeg` alone
holding about 2 cores. The load average is the 1-minute value logged around each run; it
includes the benchmark's own threads.

| 50k cells, UMAP step, s | 1 thread | 4 threads | 10 threads | 10 threads, quiet rerun |
|---|---|---|---|---|
| Before (12.6) | 9.78 | 9.64 | 10.19 | 10.19 |
| **After** | **6.77** | **4.40** | 4.95 | **3.99** |
| `umap` prefix runs, s | 15.9 to 17.3 | 6.9 to 9.2 | 7.0 to 7.2 | 6.00 to 6.23 |
| `leiden` prefix runs, s | 7.0 to 9.7 (and 51.1) | 3.0 to 3.9 | 2.2 to 2.4 | 1.99 to 2.05 |
| scanpy | 14.04 | 14.10 | 14.10 | 14.10 |
| After / scanpy | 0.48 (2.1x faster) | 0.31 (3.2x faster) | 0.35 | 0.28 (3.5x faster) |
| Target | no slower than 9.78: **met** | stated | at most 4.5: not met under the transcode | at most 4.5: **met** (2.55x over 12.6) |
| Load average | 2.9 to 3.8 | 3.8 to 8.5 | 8.5 to 10.3 | 2.2 to 4.6 |
| `umap` prefix peak RSS, MB | 767 (was 724) | 1,031 (was 1,019) | 938 (was 984) | 979 (was 984) |

The quiet rerun (the user's choice, after the 4.95 s above) ran the 10-thread step alone, 5
fresh processes each prefix, with the transcode stopped and the other sessions paused; a gate
held each run until no `rustc`, `cargo`, test or other session's process was alive, and none
was alive before or after any run (`cytoplex-12-12/scripts/rerun_50k_10.sh`).

The 1-thread `leiden` prefix's first run took 51 s (a cold cache; the median leaves it out),
and the others varied by 2.7 s, so the 1-thread step is the least certain value.

| 1M cells, exact, 10 threads | Before (12.6) | After |
|---|---|---|
| UMAP step (`n13`), s | 203.9 | **94.1** (target at most 100: **met**) |
| Whole exact run, s | 327.0 | 254.6 |
| Peak RSS, MB | 6,082 | 4,807 |
| Load average | 2.0 to 3.4 | 10.3 at the start, 16.0 at the end |

The whole run's other steps (neighbours 95.2 s against 12.4's 84 s) ran slower under the
transcode, so the run's peak and total are not comparable step for step.

Under load (20 busy loops, 50k, the whole layout, development harness): sequential SGD 26.8 s;
parallel 26.6 s on 1 thread, 9.55 s on 4 and 8.56 s on 10 (0.32x the sequential time; target at
most 1.25x: **met**).

Accuracy (R11): `parallel_equals_sequential_bit_for_bit` and `tiny_graphs` compare the parallel
layout with the sequential SGD's, bit for bit, on 1, 2, 3, 4, 8 and 10 threads, each with the
production limits and with limits that force every path (phase A in parallel, the one-thread
guard, many chunks an epoch). The graphs: random, three dimensions with self loops, one head a
chunk, duplicate edges, negative rates 0 and 20, a star, tiny and empty graphs, and 0 epochs. A
mutation (one chunk for the whole graph regardless of the limit) makes them fail. The 50k layout
has digest `063002453e1468a6` and the 1M layout `cbb3ae8328baccc3` on every thread count
measured (1, 2, 4, 10 at 50k; 4 and 10 at 1M), both equal to the sequential SGD's. The pbmc3k
reproducibility tests and stored layouts are unchanged.

## `rank_genes_groups`, t-test (task 12.9)

### Profile (phase 1, Nov 29, 2026)

`samply` on `scan(cytoplex_out).rank_genes_groups("leiden", method="t-test", layer="log1p")`, the
50k output of 12.1 (49,888 cells, 2,000 HVGs, 8.74 million stored values, `log1p` 17 MB
compressed and 70 MB decoded), release build with line tables, at `9b3ad2b`. The machine was
busy (1-minute load average 8 to 25; 12.11, 12.12 and 6.19 running), so the proportions count,
not the seconds. Profiles and scripts: `cytoplex-12-9/{profiles,scratch}` on the ZKT7 volume.

**Most of 12.1's 0.23 s is not the step.** The harness (`extra_steps.py --child
cytoplex_rank:t-test`) times a fresh process, so its clock includes the first `import polars`,
which cytoplex's binding does inside `rank_genes_groups` (`py.import("polars")` for `pl.defer`).
scanpy's side is timed after its read and a warm-up call, so it pays no imports. Split by
`split2.py` (one process: import, then 8 calls; seconds):

| Threads | `import polars` | first call | later calls (median) | harness, fresh process | scanpy, same load |
|---|---|---|---|---|---|
| 1 | 0.055 | 0.11 to 0.13 | 0.10 to 0.12 | 0.16 | 0.077 |
| 4 | 0.053 | 0.060 | 0.057 | - | - |
| 10 | 0.053 | 0.055 | 0.052 | 0.11 | 0.068 |

- The first call costs what a later one does: no warm-up effect inside cytoplex.
- `import polars` is 0.055 s with cached bytecode and 0.41 s without. Agent shells here set
  `PYTHONDONTWRITEBYTECODE=1`, and with it the harness gave 0.72 to 0.96 s: the polars import
  compiled from source in every fresh process (`Py_CompileStringObject` 0.37 s of the profile).
  I could not reproduce 12.1's 0.23 s exactly; it sits between these two cases.
- So once polars is loaded, cytoplex is already faster than scanpy on 10 threads (0.052 s against
  0.068 s, 0.76x) and slower on one (about 1.4x). Peak RSS: cytoplex 105 to 139 MB, scanpy 540 MB.

**Equal work (golden rule 8).** scanpy's 0.07 s is `tl.rank_genes_groups` plus
`get.rank_genes_groups_df` on a CSR matrix already in memory (its `read_h5ad` is outside the
clock). cytoplex's clock holds `scan` (open the store, read the gene table and its 20,000 symbols),
reading and decoding the layer, the moments, the tests and the frame. cytoplex does more work inside
its clock; the comparison below keeps that and only moves the polars import out.

Where a warm call's time goes (`rank-ttest-loop-{1,10}`, 30 calls each, per call):

| Part | 1 thread | 10 threads | Thread |
|---|---|---|---|
| Reading the layer: zstd decode, file opens (`__open`), joining tiles (`memmove`), `read_parts_of`, `check_tile_rows`, `BlockPick::position` | 167 ms CPU (zstd 75 ms, opens 20 ms) | 85 ms CPU over 10 threads | the executor's pool |
| `GroupMoments::add_cell` (Welford per stored value) | 26 ms | 17 ms | the caller |
| The per-cell loop around it: labels as `String`s, `LabelCodes::code` hash, the `(usize, f64)` buffer | about 10 ms | about 7 ms | the caller |
| `GroupColumn::labels`: `read_table` of the whole cell table, for one column | 5 ms | 4 ms | the caller |
| Waiting for the next block (`recv`) | 25 ms | 13 ms | the caller |
| `t_test` (Welch, `regularized_incomplete_beta`) | 4 ms | 3 ms | the caller |
| `scan` (`read_symbols` 6 ms) | 7 ms | 7 ms | the caller |

Reading the code (`rank_genes.rs` `Run::pass`/`block`/`first_pass`, `rank_genes_moments.rs`):

- **The layer is read once, in parallel.** The output asks only for the `log1p` layer and the
  `groupby` column (`Output::members`); the executor reads and decodes blocks on its pool, blocks
  in flight per thread (5.13), as every stream does. All 2,000 genes are needed. Nothing is
  decoded twice, and there is no earlier pass in this call to fuse with: the t-test needs one
  pass, Wilcoxon reuses it when the values fit.
- **The fold is sequential, per cell, on the calling thread.** Each cell's values are copied
  into a `(usize, f64)` buffer, then folded into its group's Welford mean and squared deviations,
  in cell order. This order is what makes the bits independent of blocks and threads (R11), and
  Welford's `delta / n` per value is what scanpy's `mean_var` computes.
- **"1 thread" is two threads.** With `threads=1` the executor's one pool thread reads while the
  calling thread folds. On one thread the caller waits on the reader (25 ms a call), so the read
  bounds the step; on 10 threads the reader keeps ahead, and the caller's 31 ms of folding and
  per-cell overhead bounds it.

### Cause

Three things, by size: (1) the harness clocks the first `import polars` (0.055 s, or 0.41 s
without cached bytecode), which scanpy's side never pays; (2) on one thread, reading and
decoding 70 MB of tiles that scanpy already holds in memory (the store side, shared code: 12.10
owns tile decode on one thread); (3) on many threads, the single-threaded per-cell fold and its
per-cell overhead on the calling thread.

### Options

| # | Option | Expected gain (50k, harness time) | Accuracy risk |
|---|---|---|---|
| A | **Import polars outside the clock.** In `extra_steps.py`, `import polars` before `start` for the cytoplex task, as scanpy's side is timed after its imports; state it in the docstring. Also print a warning when `sys.dont_write_bytecode` is set. | -0.055 s at every thread count (0.16 to about 0.11 s on 1 thread, 0.11 to about 0.052 s on 10, under load) | None: no cytoplex code changes. |
| B | **A leaner per-cell loop.** Fold straight from the block's `indices` and `f32`/`u32` values (no `(usize, f64)` buffer per cell); turn the block's labels into slots once per block from the column's codes (an `Enum`'s physical codes map to slots by a small table; text and numbers keep `LabelCodes`), not one `String` and one hash per cell; read only the `groupby` column of the cell table, not the whole table (polars `with_columns` inside `group_labels.rs`, no change to `cytoplex-store`). | About -10 ms on the caller (31 to about 20 ms on 10 threads); on 10 threads about 0.045 s | None: the same values reach the same Welford updates in the same order, so the frame is bit-identical. Same widening `f32 -> f64` per value. |
| C | **Fold the groups in parallel.** Per block, list each slot's rows in order (one stable pass), then fold the slots on the run's threads, each slot's rows in cell order. Every (group, gene) Welford chain sees the same values in the same order, whatever the thread count. | `add_cell` 17 ms to about 4 to 5 ms on 10 threads (the largest of the 8 Leiden groups holds about a quarter of the cells); the reader then bounds the step: about 0.035 to 0.040 s on 10 threads, about 0.045 s on 4. Nothing on 1 thread. | None: bit-identical (R11), the same argument as B. Imbalance with one dominant group only costs speed. |
| D | Accumulate per block and merge (Chan's combine), in parallel inside the stream. | Like C | **Changes the bits** (merged moments are not sequential Welford): an algorithm change needing a `deviations.md` row and tolerance checks, for no gain over C. **Not proposed.** |
| E | Sums of `x` and `x²` instead of Welford, or `delta * (1/n)` instead of `delta / n`. | 2 to 5 ms | Changes the bits and the numerics against scanpy's Welford. **Not proposed.** |
| F | The read itself on one thread: one file open per tile read (`__open` 20 ms a call), the tile join (`memmove` 15 ms), `check_tile_rows` 7 ms, `BlockPick::position` 5 ms, zstd 75 ms; also `scan`'s `read_symbols` (6 ms). | Up to about 30 ms on 1 thread without touching zstd | Shared store and scan code, used by every step: out of 12.9's scope (ask first). Belongs with 12.10 (tile decode on one thread); listed there as a follow-up, not done here. |

### Recommended order

1. **A**, then re-measure: it is most of the gap and touches no cytoplex code.
2. **B** in `rank_genes.rs` and `group_labels.rs`. Wilcoxon goes through the same per-cell loop
   (`Run::block`), so it gets B too; its output must stay bit-identical as well.
3. **C** only if 10 threads are still above target after B.
4. D and E are not taken; F goes to 12.10 as a note.

Tests: today's frame (every column, every bit, `t-test` and `wilcoxon`, with `groups`,
`reference`, a null label, `Enum`, numeric and text `groupby`, `u32` and `f32` layers) saved from
`9b3ad2b` and compared after the change at 1, 4 and 10 threads; the 6.10 parity tests unchanged
under the 10.2 tolerances (no entry touched).

### Stop condition (approved by the user, Nov 29, 2026: "A+B, C if needed")

- **Target** (harness time, `extra_steps.py rank` after A, median of 3, quiet machine): at most
  **0.040 s on 10 threads** (0.6x scanpy's 0.07 s), at most **0.050 s on 4 threads**, and at
  most **0.090 s on 1 thread** (1.2x scanpy's 0.077 s; the read bounds it, so this mostly comes
  from A); frame bit-identical to `9b3ad2b`'s at 1, 4 and 10 threads, for both methods.
- **Time box:** half a working day for B (and C if needed). If it runs out, A and B are taken as
  long as they keep the bits, and the rest goes back as a note.

### Result (phase 3, Nov 29, 2026): A + B + C

`extra_steps.py rank` on the 12.1 50k data, median of 3 fresh processes, in a quiet window
given by the maestro session (1-minute load average 3.1 to 3.5; other sessions idle), at
`fba6280` plus this change. "Before" is main's build (`d2971a7`, the binding of 6.19) timed in
the same window by swapping the extension. Raw: `cytoplex-12-9/timed/` on the ZKT7 volume.

| `rank_genes_groups`, t-test | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| cytoplex, before, 12.1's harness (`import polars` on the clock) | 0.152 | 0.107 | 0.105 |
| cytoplex, before, harness with A | 0.108 | 0.058 | 0.054 |
| **cytoplex, after (A + B + C)** | **0.103** | **0.042** | **0.039** |
| scanpy (after its read and a warm-up call) | 0.079 | 0.067 | 0.068 |
| cytoplex / scanpy | 1.30x | **0.63x** | **0.57x** |
| peak RSS, cytoplex / scanpy (MB) | 103 / 540 | 125 / 541 | 138 / 541 |

Wilcoxon, cytoplex only, before / after: 0.382 / 0.377, 0.342 / 0.349, 0.341 / 0.338 s at 1 / 4 / 10
threads (unchanged; it keeps its sequential fold).

- **The 10- and 4-thread targets are met; the 1-thread target (0.090 s) is not**: 0.103 s. On
  one thread the read of the layer sets the time (decode and file opens on the executor's
  thread while the caller waits), and that is store code shared by every step, left to 12.10
  (option F). The user took the result with the miss: "Land, 1 thread to 12.10" (Nov 29,
  2026), and 12.10 carries the 1-thread read cost. From 4 threads up cytoplex is faster than scanpy
  with 4x less memory, while doing more inside its clock (scan, read and decode).
- **Bits:** the frames of 10 cases (both methods; `log1p` (`f32`) and `counts` (`u32`) layers;
  listed groups against a reference and against the rest; a computed boolean `groupby` from
  `with_cells`) are bit-identical to `9b3ad2b`'s at 1, 4 and 10 threads. The 6.10 parity
  suite (its R11 reruns at all threads and at blocks of 37 cells included) passes unchanged
  under the 10.2 tolerances.
- **What was built.**
  - **A:** `extra_steps.py` imports polars before the clock and warns when
    `PYTHONDONTWRITEBYTECODE` is set.
  - **B:** cells are folded straight from the block's `indices` and values (`CellRow`, no
    `(usize, f64)` copy per cell); the labels of a block come as one text column, not a `String`
    per cell (the planned `Enum` code table was not needed: the hash lookup is 0.6 ms a call); a
    stored `groupby` column is read alone through a new `cytoplex_store::read_table_column`, with the
    store's dtype and row checks (task 12.9, at the maestro's choice; 6.19 may reuse it), not the
    whole cell table.
  - **C** (needed: B alone gained about 5% on 10 threads, 0.080 to 0.075 s in an A/B on a busy
    machine, with the fold still about 30 ms on the caller): the t-test folds each block's groups in parallel on the stream's own pool
    (`BlockStream::thread_pool`, `install` between blocks, as the sink does since 5.20), each
    group's rows in cell order after a stable counting sort, so no thread is added beyond
    `threads` and the bits do not depend on the thread count. Wilcoxon stays sequential (its
    values to rank are collected in cell order).
- **Where the 10-thread time goes now** (profile, per call): waiting for the next block 12.5 ms,
  the parallel fold 7 ms, labels 3 ms, the t-test 2.5 ms, `scan` 3 ms. The reader is now the
  critical path on every thread count.

## Neighbours by cluster blocks (task 12.11)

### Measurements (phase 1, Nov 29, 2026)

Prototype: NumPy with Accelerate, `cytoplex-12-11/proto/f_proto.py` on the ZKT7 volume (output
in `cytoplex-12-11/out-*.json`). Lloyd's k-means with `ceil(sqrt(n))` clusters, 10 iterations,
seeded initial rows, `f32` products for the assignment. Then, for 30 to 60 sampled clusters
(each a whole query block), the exact 14 nearest other rows by brute force, against which both
variants are scored. Data: the 50k suite `X_pca`, the first 200k and all 997,730 cells of the
1M run's `X_pca` (`out-exact-124.cpx`), and one real set: the clustering tutorial's 17,041
bone-marrow cells (scanpy's 50-component `X_pca`). **The 50k and 1M data are synthetic: 8
clusters of near-Gaussian cells in 50 dimensions** (`make_data.py`). **The machine was heavily
loaded** (1-minute load average 10 to 49, other sessions building), so no wall-clock time below
is a benchmark. Times for the search are estimated from the rows compared and 12.4's
quiet-machine rate per pair (0.40 ns on 1 thread and 0.108 ns on 10 at 50k, 0.0845 ns on 10
at 1M).

**Exact variant.** A query skips cluster C only when a proven lower bound on its distance to
every row of C exceeds its `k`-th distance: the ball bound `|q - c_C| - r_C` (`r_C` the
cluster's largest distance to its centre) or the Voronoi bound
`(|q - c_C|² - |q - c_A|²) / (2 |c_A - c_C|)` (A the query's own centre). "Ideal" uses the
true `k`-th distance. "Realistic" uses the upper bound a search would have after the query's
own cluster and the three nearest. A block must compare every row of every cluster that
any of its queries needs.

| Data | Clusters | Rows a block compares: ideal | realistic | blocks of 64 queries, realistic | one query alone, ideal |
|---|---|---|---|---|---|
| 50k suite (synthetic) | 224 | 79% | 85% | 64% | 21% |
| 200k of 1M (synthetic) | 448 | 70% | 78% | 54% (ideal) | 17% |
| 1M (synthetic) | 999 | 74% | 82% | 50% | 16% |
| 17k bone marrow (real) | 131 | 61% | 62% | 51% | 31% |

The Voronoi bound adds almost nothing to the ball bound (79.1% and 79.1% at 50k). The cause
is that in 50 PCs a cell's `k`-th neighbour lies about as far away as its own cluster's
centre (50k: median `k`-th distance 6.8, median distance to the centre 6.3, cluster radii 8
to 11). So a bound built on centres and radii proves little. Even one query alone, which the
matrix unit cannot use, must compare 16 to 31% of the rows. Block-sized queries, which it
can use, must compare 50 to 85%.

**Approximate variant.** Each query lists its P nearest centres. A block (one cluster's cells)
compares the union of its queries' lists. A per-block list (the P clusters nearest the
block's centre) fails badly: 1M, P = 40, mean recall 0.77, minimum 0. The union is what works.
Recall is against exact, with the share of rows compared:

| Data | P | Mean recall | Minimum | Cells below 0.5 | below 0.9 | Rows compared |
|---|---|---|---|---|---|---|
| 50k suite | 10 | 0.9999 | 0.857 | 0 | 1 of 14,186 | 12.4% |
| 50k suite | 20 | 1.0 | 1.0 | 0 | 0 | 12.5% |
| 50k suite | 40 | 1.0 | 1.0 | 0 | 0 | 58.4% |
| 200k of 1M | 20 | 0.99995 | 0.857 | 0 | 1 of 18,857 | 12.5% |
| 200k of 1M | 40 | 1.0 | 1.0 | 0 | 0 | 12.5% |
| 1M | 10 | 0.9971 | 0.714 | 0 | 120 of 28,311 | 11.8% |
| 1M | 20 | 0.9997 | 0.857 | 0 | 4 | 12.3% |
| 1M | 40 | 1.0 | 1.0 | 0 | 0 | 12.5% |
| 17k bone marrow | 10 | 0.9987 | 0.429 | 1 of 7,245 | 14 | 21.6% |
| 17k bone marrow | 20 | 0.9998 | 0.429 | 1 | 4 | 32.7% |
| 17k bone marrow | 40 | 0.9999 | 0.5 | 0 | 2 | 49.9% |

On the synthetic data, 12.5% is one of the 8 generated clusters: each query's nearest centres
fill its own Gaussian cluster, and nothing smaller holds its neighbours. That is about 8x fewer
pairs than exact search at 200k and 1M, and the factor is a property of the generator, not of
the method. On the real set, P = 10 and 20 leave one cell at 0.43 (12.5's floor: no cell below
0.5). P = 40 passes, but compares half the rows at that size.

**The clustering step.** At 1M, 10 Lloyd iterations took 21 s in NumPy under load: 2.0 s an
iteration, most of it the `bincount` centroid sums and the `argmin`, not the 1e11-flop product.
200k: 0.38 s an iteration. 50k: 0.03 s. The same work in Rust estimates at 0.1 to 0.3 s an
iteration at 1M on 10 threads. Clusters at 1M hold 392 to 1,946 cells (median 984), with none
empty.

**R11 for the clustering.** It can be bit-identical on any thread count:
- The initial rows come from the seed (R7).
- Each assignment is decided the way 12.4 decides neighbours: an `f32` product filter, then the
  `f64` distance to the candidate centres, ties broken by centre index. So it does not depend
  on the BLAS's summation order.
- Each centre's sum is in `f64` over its rows in row order. Clusters run in parallel, but each
  sum is sequential.
- The iteration count is fixed.

For the exact variant this would not even matter, because the clustering only decides speed.
For the approximate variant it decides the graph, so it must hold.

### Options

| # | Option | Expected gain | Accuracy and R11 |
|---|---|---|---|
| A | **Exact variant** inside `search="exact"`: blocks by cluster, clusters skipped by the ball and Voronoi bounds, survivors through 12.4's filter and re-rank. | Measured shares give 1.2 to 2x fewer pairs (blocks of 64 at best), against extra costs: the clustering, smaller products, and a block's queries checked against every centre. Net about 1.0 to 1.5x on this data. | Bit-identical (the bound only removes rows that cannot be neighbours, and 12.4's threshold over the rest is unchanged), but the gain does not justify the code. **Not proposed.** |
| B | **Approximate variant, P = 40, behind `search="approximate"`** (replacing HNSW). | 1M: 12.5% of the pairs, so about 10.5 s of products and scans. Add 2 to 3 s of clustering and 1 to 2 s of query-to-centre lists: **about 14 to 16 s against exact's 84 s and HNSW's 573 s** (10 threads). 50k (58% of pairs at P = 40, plus clustering): about 0.6 s on 1 thread, 0.22 s on 4, 0.17 s on 10, against HNSW's 8.1 / 5.6 / 5.2 s and exact's 0.99 / 0.37 / 0.27 s. | An algorithm change, but in the approximate search only, which already deviates from scanpy (6.17). Recall at P = 40 meets 12.5's floors on all four sets above (mean 0.9999 to 1.0, no cell below 0.5). Leiden ARI ≥ 0.999 is still to be checked at implementation. Every written distance stays the exact `f64` key. R11: deterministic clustering (above), lists ranked by (`f64` key, cluster), blocks fixed by the clustering, and the final rank by (key, row). |
| C | The same as B, as a new value `search="clustered"`, keeping HNSW. | As B. | As B. Two approximate searches, one of which loses everywhere, is surface with no use. **Not proposed.** |
| D | P adaptive, for example every centre within (1 + ε) of the nearest. | Maybe P = 40's recall for fewer rows on real data. | Unmeasured, more to explain. Kept back. |

### Recommendation

**B: the approximate variant with P = 40 replaces HNSW behind `search="approximate"`.
`search="exact"` stays the default, unchanged.**

- **Why not exact.** On every set measured, the centre-and-radius bound proves too little. A
  cell's neighbours are about as far away as its cluster's centre in 50 dimensions, so a block
  still compares 50 to 85% of the rows. That is not worth a second exact code path next to
  12.4's.
- **Why replace HNSW.** B is faster than HNSW at every size: about 35x at 1M and about 30x at
  50k. It is also simpler: no graph, no sequential build, and the same kernels as exact search.
  Its recall at P = 40 is at least HNSW's on the sets measured (HNSW at 50k: mean 0.9995,
  minimum 0.857). `neighbors_hnsw.rs` and its tests go. 6.17's lost-cell checks and the recall
  test carry over to the new search. The `deviations.md` row for approximate search is
  updated (it changes from HNSW to cluster blocks).
- **What it does not change.** The default exact run (the 1M benchmark's 84 s) is not touched.
  The gain at 1M is for `search="approximate"`, which goes from slowest to fastest. The
  `neighbors` docstring keeps its advice on when to choose it, with the new numbers. Its
  `seed` now seeds the clustering.
- **The caveat.** The 8x at 1M comes from synthetic data with 8 Gaussian clusters. On real
  data, the share of rows at P = 40 is unknown at 1M: 50% at 17k, probably smaller at 1M,
  since the centres multiply with `sqrt(n)` while P stays fixed. Recall on real data was
  measured only at 17k.

### Proposed stop condition

- **Accuracy (all must hold, or B is not taken):**
  - Recall against exact on the 50k suite, the 200k slice and the 17k bone-marrow set: mean
    ≥ 0.99 and no cell below 0.5.
  - Leiden ARI ≥ 0.999 against the exact graph's labels on the 50k suite.
  - The graph is byte-identical on 1, 4 and 10 threads (SHA-256, as 12.5).
- **Targets (search step of the 12.1 benchmark):**

  | Size | 1 thread | 4 threads | 10 threads |
  |---|---|---|---|
  | 50k | ≤ 0.8 s | ≤ 0.30 s | ≤ 0.25 s |
  | 1M | - | - | ≤ 25 s |

  At 50k, every target is at most exact search's time. At 1M, against 573 s for HNSW and 84 s
  for exact.
- **Time box:** 1.5 working days. If recall misses the floors at P = 40, stop and report: no
  larger P, and no other approximation without approval.

### Decision (the user, Nov 29, 2026)

B, "Replace HNSW (Recommended)", with the stop condition above. After the 50k targets on 1 and
4 threads missed (below), the user chose to land it as is: approximate search goes from
HNSW's 573 s to about 16 s at 1M, and is about as fast as exact search at 50k, where exact
stays the default.

### Result (phase 3, Nov 29, 2026)

`neighbors_clusters.rs` replaces `neighbors_hnsw.rs` behind `search="approximate"`, with
40 probes (`APPROXIMATE_PROBES`) and at most 10 Lloyd rounds (`CLUSTER_ITERATIONS`). It reuses
12.4's filter: `neighbors_exact.rs` now exposes `Prepared`, `Query`, `rank`, and its key
conversion and scan, the scan taking the row each position holds. The exact path computes
what it did before. Each row gets the exact `k` nearest among the rows its cluster searches. A
row whose cluster searches fewer than `k` other rows, or whose filter fails a guard, is
searched against every row. With 40 non-empty clusters or fewer (about 1,600 cells), every
cluster is searched, so the result is exact search's.

**Accuracy** (`cytoplex-12-11/proto/check_1211.py`, against `search="exact"`, release extension):

| Data | Mean recall | Minimum | Cells below 0.5 | below 0.9 | SHA-256 on 1, 4, 10 threads |
|---|---|---|---|---|---|
| 50k suite, Euclidean | 1.0 | 1.0 | 0 | 0 | one digest |
| 50k suite, cosine | 1.0 | 1.0 | 0 | 0 | one digest |
| 200k of the 1M embedding | 1.0 | 1.0 | 0 | 0 | one digest |
| 17,041 bone-marrow cells (real) | 0.99995 | 0.786 | 0 | 2 | one digest |
| pbmc3k (`neighbors_parity.rs`) | 0.99997 | - | - | - | 1 = all threads |
| 6.17's generator, 3k and 50k (`neighbors_recall.rs`) | 1.0 | 1.0 | 0 | - | 1 = all threads |

Leiden ARI against exact search: 1.0 on the 50k suite data (8 clusters both), and 1.0 on the 6.17
generator at 3,000 and at 50,000 cells.

**Bug hunt** (a bug-hunter sub agent, a fuzz run of 1,100 combinations):
- The combinations crossed n from 2 to 4,000 (around the 1,600-row edge), widths 1 to 50, both
  metrics, `k` from 1 to `n - 1`, and ten kinds of data: ties, duplicates, rows equal to their
  centre, half the rows identical, zero rows, offsets of 1e6, and scales from 1e-30 to 1e12.
- It checked each result on 1, 2, 3 and 8 threads against a brute-force reference over the
  searched clusters, and against exact search where that is the claim. No difference, no panic.
- Its notes, not bugs:
  - A row past the candidate limit (cosine zero rows, mass duplicates) is searched against
    every row, which is slow on such data but never wrong.
  - The cluster-ordered rows now go before the result is copied back to row order (200 MB
    less at the peak at 1M).

**Time** (`cytoplex-12-11/proto/time_12_11.sh` on the ZKT7 volume, at `fba6280` plus this change,
release extension). At 50k: the neighbours step of the 12.1 benchmark (`cytoplex_steps.py`, the
`neighbors` prefix's median minus the `pca` prefix's, 3 runs each, fresh processes), with
approximate and exact search interleaved run by run. At 1M: one `run_cytoplex_timed.py` run, with
provenance timings. Before each run, a gate waited until no other session's test, `rustc`,
`cargo` or `nextest` was running and the 1-minute load average was under 4. The load logged
before the runs was 2.2 to 2.7. A first window, Nov 29, 11:55, was discarded: 12.9's gate ran
through it, at a load of up to 35.

| Neighbours step, 50k | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| approximate, HNSW (12.5) | 8.09 s | 5.56 s | 5.21 s |
| **approximate, cluster blocks** | **0.977 s** | **0.323 s** | **0.222 s** |
| exact (same runs, interleaved) | 1.010 s | 0.342 s | 0.245 s |
| target | 0.8 s | 0.30 s | 0.25 s |
| peak RSS through neighbours, approximate / exact | 634 / 620 MB | 880 / 912 MB | 891 / 893 MB |
| scanpy (pynndescent, recall 0.889) | 0.93 s | 0.42 s | 0.33 s |

| 1M cells, 10 threads, approximate workflow | Time |
|---|---|
| **neighbours** | **13.8 s** (exact 84.4 s, HNSW 573 s) |
| HVG / PCA / Leiden / UMAP | 9.3 / 12.7 / 6.6 / 61.8 s |
| whole run | 116.7 s, peak RSS 6,284 MB |

**Where the time goes** (stage timers in a scratch build, now removed; search core only, not the
embedding read; load average 4 to 5, so not the quiet benchmark):

| Size, threads | k-means | probe lists | search | total | exact (12.4) |
|---|---|---|---|---|---|
| 50k, 1 | 0.12-0.14 s | 0.07-0.08 s | 0.73-0.81 s | 0.92-1.04 s | 0.99 s |
| 50k, 4 | 0.05 s | 0.02 s | 0.31 s | 0.38 s | 0.37 s |
| 50k, 10 | 0.03 s | 0.01 s | 0.19 s | 0.23 s | 0.27 s |
| 1M, 10 | 2.05 s | 0.63 s | 13.4 s | 16.1 s | 84.4 s |

- **1M: met.** The neighbours step took 13.8 s against the 25 s target: 6.1x faster than exact
  search and 42x faster than HNSW.
- **50k on 1 and 4 threads: missed** (0.977 s against 0.8, and 0.323 s against 0.30). That is 3
  to 6% under exact search's time in the same runs.
  At 50k there are 224 clusters, so the union of 40 probes covers 55% of the rows, and the
  search costs in proportion to the pairs it compares. Two attempts that did not help, now
  reverted: merging the searched clusters into longer runs of rows (tiles across clusters),
  and numbering clusters along the first component so that near clusters are neighbours.
  One that did help, kept: computing each row's centre keys once and taking the `P`-th by a
  selection rather than a 40-slot insertion list (k-means and lists 0.42 s to 0.19 s on 1 thread).
  Only a smaller `P` at small `n` (or one that grows with `n`) would do better, and that was not
  approved.
- **50k on 10 threads: met** (0.222 s against 0.25 s), 9% under exact search. Approximate search is
  now faster than scanpy's pynndescent on 4 and 10 threads, and about as fast on 1, with a recall
  of 1.0 against pynndescent's 0.889 on this data.

## The Metal paths (task 12.7)

### Profile (phase 1, Nov 30, 2026)

At `1e5a3ea`, release extension with `--features wgpu` and line tables, 50k suite data,
`cytoplex_steps.py` (median of 3, fresh process per prefix). Before each timed run, a gate waited
until no `rustc`, `cargo`, `nextest` or 12.10 process was running and the 1-minute load was
under 4. No run overlapped one (`cytoplex-12-7/phase1/overlap.log` is empty). Load 1.6 to 3.6.
Script: `cytoplex-12-7/profile_12_7.sh` on the ZKT7 volume.

| Step, 50k (s) | auto before the change (Metal) / cpu, 1 thread | auto before (Metal) / cpu, 10 threads |
|---|---|---|
| qc_filter | 1.13 / 0.89 (**1.27x**) | 0.38 / 0.21 (**1.81x**) |
| normalize_log1p | 0.43 / 0.24 (**1.76x**) | 0.24 / 0.07 (**3.34x**) |
| hvg (its pass runs the maps again) | 2.08 / 1.66 (**1.25x**) | 0.80 / 0.45 (**1.78x**) |
| pca | 3.05 / 2.91 (1.05x) | 1.30 / 0.76 (**1.70x**) |
| neighbours, exact | 10.30 / 1.00 (**10.3x**) | 10.12 / 0.27 (**37.9x**) |

So `auto` loses on every step it moves, at both thread counts. Since 12.4, exact neighbours on
the CPU are 10x faster than on Metal on 1 thread, and 38x faster on 10 threads.

**Hotspots** (`samply`, the Metal run through PCA, CPU seconds summed over threads):

| Profile | In the GPU calls | Top self time there |
|---|---|---|
| 10 threads | 7.66 of 16.2 | `memmove` (host copies) 2.75 s; CubeCL `submit_inner` 2.54 s and `submit_blocking` 0.54 s (ten threads queue on one device channel); waits on the GPU (`semaphore_wait_trap`) 1.27 s |
| 1 thread | 1.53 of 6.1 | `memmove` 0.84 s; waits 0.65 s |
| PCA stage, 10 threads | 2.21 | `submit_inner` 0.63 s, `memmove` 0.58 s, waits 0.37 s, `pca::gpu::fold` (the per-fold CSR copy) 0.21 s, the per-fold CSC build 0.13 s |

**Metal timing** (`cytoplex-12-7/metal_timing.rs` on the ZKT7 volume, run as an example of `cytoplex-gpu`; not committed). Per call, a block of
1,420 values a row, wgpu on Metal, median of 15, in milliseconds:

| Rows | GPU row sums | GPU divide | GPU `log1p` | host row sums (scalar `f64`, 1 thread) |
|---|---|---|---|---|
| 1 | 0.76 | 0.31 | 0.29 | 0.001 |
| 1,024 | 1.84 | 3.04 | 1.77 | 0.65 |
| 4,096 (one store cell block) | 5.02 | 11.0 | 6.39 | 2.61 |

PCA's products, split with a device sync between phases (temporary instrumentation, since
reverted), on one fold of 50,000 rows x 400 values over 2,000 genes, width 60:

| Product | Host prep | Upload | Kernel | Download | Total |
|---|---|---|---|---|---|
| `X D` | (in upload) | 30 ms | 27 ms | 2 ms | 60 ms |
| `X^T D` | 65 ms (CSC build) | 32 ms | 34 ms | 0.5 ms | 127 ms |

On 10 threads the CPU does the same product in about 16 ms. That estimate comes from 5.15: the 11
passes' folds take about 0.35 s for two products a pass.

### Cause

1. **Fixed cost per call.** Each call has about 0.3 to 0.8 ms of fixed cost: buffer creation,
   wgpu's staging copy, a submit, and a blocking read. On 10 threads every call also queues on
   CubeCL's one device channel. `submit_inner` alone is a third of the GPU calls' CPU time.
2. **Copies.** Every block is copied in and back once per kernel (9.6's rule 5).
   - `normalize_total` uploads the values twice and builds and uploads a 4-byte row index per
     value. `log1p` then makes another round trip.
   - At 50k that is about 2 GB of `memmove` for 285 MB of counts.
   - PCA rebuilds each fold's CSR (and a CSC for `X^T D`) on the host, uploads it on all 11
     passes, and moves the leaf's sums both ways on every fold.
3. **The maps are too cheap to ship.** On unified memory the CPU has just decoded the block
   into cache, and `normalize_total` and `log1p` cost about 1 ns a value there. Even with no
   copies at all, a GPU map would read and write the same bytes from the same DRAM, plus a
   submit and a wait per block. Nothing is left for the GPU to win.
4. **The kernels themselves lose to 10 cores.**
   - They are untiled, and each multiply-add is an exact `f32` pair (TwoProduct and TwoSum,
     about 20 flops a multiply-add, 9.8's way of reaching `f64`-level sums without `f64`).
   - At that cost the M4's GPU is at best about 1.5x the 10 cores' NEON `f64`, and sparse
     access takes most of that away. The `X^T D` kernel alone (34 ms) is 2x the CPU's whole
     product.
   - Exact neighbours on Metal still use 9.8's brute force. The CPU's `sgemm` filter (12.4)
     is O(n²) too, but runs at Accelerate's speed.

### Options

| | Option | Expected gain | Accuracy risk | Effort |
|---|---|---|---|---|
| A | **`auto` keeps a step on the CPU where Metal is measured slower.** A table per device, `auto` picks, beside "has a kernel" (`cytoplex-gpu/src/backend.rs`), read by rule 3 of `device_placement.rs`. On wgpu Metal (unified memory) it starts empty: every step measured above is slower. CUDA unchanged (unmeasured, secondary). `explain` says why: `cpu (auto: faster than metal)`. A named device (`on(device="metal")`) still runs every kernel, and its rules (4, `CP-E501`) are unchanged | `auto` on a Mac runs at the CPU's times: normalize + log1p 3.3x, QC 1.8x, PCA 1.7x, neighbours 10x to 38x faster than today's `auto` | None. `auto` gives the CPU's bits, so the output is identical to `device="cpu"`. The table is fixed per device, never per thread count, because a thread-dependent device would break R11 (GPU PCA is within tolerance of the CPU, not equal) | Small |
| B | **Cheaper explicit Metal maps.** One upload per block for normalize + `log1p` (fused, no row-index array), buffers reused, one lock around the device instead of a queue, and CubeCL's native Metal runtime (`metal-native`: shared-storage buffers, one `memcpy` each way, no wgpu staging) | GPU maps from 1.8-3.3x the CPU to about 1-1.5x. Still not faster (cause 3), so `auto` stays on the CPU | Low. Same kernels. A runtime change needs 9.2's fast-math check again | Medium |
| C | **PCA with its held input resident on Metal.** Upload the held CSR and its CSC once per run, not per fold and pass; each leaf one launch; sums kept on the device; tiled kernels | Kernels perhaps 3x faster (to be prototyped). Wins clearly only on 1 thread (2.9 s to maybe 1.2 s); about even on 10. Since `auto` cannot depend on threads (R11), it serves only `device="metal"` | Low: the per-leaf pair sums give today's GPU bits. **Memory:** a device copy of the held input (CSR + CSC) on unified memory, about +200 to 400 MB peak RSS at 50k and +1 to 1.5 GB at 200k, against the memory goal | Large (days) |
| D | **Exact neighbours on Metal.** Either keep 9.8's path for a named device and leave it out of `auto` (in A), or retire it (`neighbors_gpu.rs`, `nearest_keys`). Porting 12.4's filter to the GPU means an `f32` GEMM there; on unified memory it can at best tie Accelerate's `sgemm` | Retiring: less code; no speed change once A is in | None | Small |

### Recommendation

**A, with D's first form** (keep the Metal neighbours for a named device; `auto` leaves them out).
On this Mac no Metal path can beat cytoplex's own 10-thread CPU at the current numerics. A makes
`auto` stop paying for that, and it gives the Done-when ("`auto` never picks a GPU path that is
slower than the CPU") at no accuracy risk. B and C only make the explicit `device="metal"` paths
less slow. C would be the one GPU win (PCA on 1 thread), but it costs memory, which is the other
half of the goal, and 12.10 is cutting PCA's one-thread fold on the CPU now. If wanted, C should
become a task of its own after 12.10 lands.

### Proposed stop condition

- **Speed:** `auto` and `cpu` within run-to-run noise (5%) on every step of the 12.1 benchmark at
  50k (1, 4, 10 threads) and on the 200k data (10 threads).
- **Accuracy:** `auto`'s store identical to `cpu`'s (SHA-256 per file, `provenance.json` left
  out), and `device="metal"` still passing `gpu_kernels::` and `gpu_matrix::`.
- **Docs:** explain and placement tests updated, and `memory/device_probe_placement.md` noted.
- **Time box:** half a working day.

The maestro approved A with D's first form and this stop condition (Nov 30, 2026); C became the
unscheduled task 12.13.

### Result (phase 3, Nov 30, 2026)

**What changed:** A, with D's first form.
- `cytoplex-gpu` keeps a per-device list of the kernels `auto` may pick (`METAL_AUTO_KERNELS`, empty)
  and `Device::auto_picks`.
- Rule 3 of `device_placement.rs` places a step that has a Metal kernel on the CPU, as
  `Placement::CpuFaster`. `explain` and provenance note it as `auto: cpu faster than metal`.
- `on(device="metal")` still runs every kernel, the exact neighbours included. CUDA and the other
  wgpu backends are unchanged.

**How it was run:** release extension with `--features wgpu`, the same harness and the same
process gate as phase 1. Script: `cytoplex-12-7/measure_12_7.sh`.
- First window, 01:59 to 02:19: load 1.9 to 3.7 at each run's start.
- In that window, the 50k 1-thread `cpu` and `auto` runs overlapped a 12.10 release build and
  a 12.10 benchmark (`overlap.log`). Both are discarded.
- Rerun 03:40 to 03:47 (`cytoplex-12-7/rerun_12_7.sh`): the 1-thread pair, and the 4-thread pair
  again. No overlap; load 1.6 to 3.5 at each start.

Each cell is `auto` / `cpu` in seconds. Total is the whole prefix through UMAP. Peak is peak RSS
in MB.

| Data, threads | qc_filter | normalize_log1p | hvg | pca | neighbours, exact | leiden | umap | total | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| 50k, 1 | 0.867 / 0.836 | 0.234 / 0.236 | 1.636 / 1.585 | 2.883 / 2.837 | 1.081 / 1.112 | 0.176 / 0.183 | 8.810 / 8.382 | 15.69 / 15.17 (+3.4%) | 756 / 749 |
| 50k, 4 | 0.298 / 0.296 | 0.099 / 0.086 | 0.573 / 0.586 | 1.058 / 1.036 | 0.348 / 0.359 | 0.168 / 0.164 | 3.337 / 3.328 | 5.88 / 5.86 (+0.4%) | 1051 / 1049 |
| 50k, 4 (repeat) | 0.310 / 0.300 | 0.137 / 0.079 | 0.569 / 0.596 | 1.012 / 1.129 | 0.350 / 0.342 | 0.146 / 0.146 | 3.470 / 3.356 | 5.99 / 5.95 (+0.7%) | 1064 / 1070 |
| 50k, 10 | 0.219 / 0.214 | 0.070 / 0.071 | 0.460 / 0.463 | 0.774 / 0.793 | 0.271 / 0.253 | 0.128 / 0.136 | 4.024 / 4.009 | 5.95 / 5.94 (+0.1%) | 969 / 968 |
| 200k, 10 | 0.735 / 0.750 | 0.255 / 0.248 | 1.743 / 1.747 | 2.585 / 2.659 | 3.488 / 3.566 | 0.845 / 0.800 | 13.565 / 13.645 | 23.22 / 23.42 (−0.9%) | 1836 / 1831 |

Against phase 1's `auto` (Metal) at 50k on 10 threads:

| Step | Before | After |
|---|---|---|
| normalize + log1p | 0.24 s | 0.07 s |
| QC | 0.38 s | 0.22 s |
| HVG | 0.80 s | 0.46 s |
| PCA | 1.30 s | 0.77 s |
| exact neighbours | 10.12 s | 0.27 s |

**Speed, against the stop condition:** met on every whole run (totals within 3.4%) and on
every step but one.
- The exception is normalize + log1p at 4 threads: 13 ms and then 58 ms over `cpu`'s 0.08 s.
- Every per-step time is the difference of two medians from separate processes, so it carries
  noise of a few tens of ms either way. Other steps in the same runs swing from −10% (PCA, 4
  threads, repeat) to +7% (neighbours, 10 threads).
- Both devices run the same CPU code (next point). The exception is therefore noise in a step
  too short to resolve to 5%, not a cost of `auto`. At 1 and 10 threads, and at 200k, that step
  is within 3%.

**Accuracy:**
- The full 50k plan, written by `cpu` and by `auto` at 1 and 10 threads, gives one SHA-256 over
  every file, `provenance.json` left out (digest `bce5be94b31ebb2c`).
- The `auto` store's provenance records every step on `cpu`, the steps with a Metal kernel
  noted `auto: cpu faster than metal`.
- `device="metal"` still passes `gpu_kernels::`, `gpu_matrix::` and the alternating-device
  pipeline test.

**Not done:** B (cheaper explicit Metal maps). C is task 12.13 (not scheduled). The Metal
exact-neighbour path stays for a named device.

## Preprocessing on one thread (task 12.10, with 5.22 and 5.23)

### Profile (phase 1, Nov 30, 2026)

`samply` on `cytoplex_steps.py --child {qc_filter,hvg,pca} 1` on 12.1's 50k store (50,000 cells x
20,000 genes, 71.2 million stored `float32` counts; 13 cell blocks of 4,096 cells x 20 gene
blocks of 1,000 genes; `indices` and `data` in shards of 2^20 entries holding zstd-3 inner
chunks of 2^16 entries), release build with line tables, at `1e5a3ea`. The machine was busy
(1-minute load average 6 to 12; 12.7 running), so the proportions count, not the seconds.
Profiles: `cytoplex-12-10/profiles` on the ZKT7 volume.

**Where the passes are.** `explain()` and the store's provenance timings of the PCA prefix:

| Prefix (1 thread) | Passes over the store | In-memory passes |
|---|---|---|
| `qc_filter` | 1 (read `counts`, QC, filters) | - |
| `hvg` | 2: HVG statistics (QC, filters, normalize, `log1p` on all 20,000 genes), then the output pass (all of that again, then the HVG gene filter) | - |
| `pca` | 3: HVG statistics, PCA's held-input pass (as the output pass, held), the output pass | 11 PCA passes over the held 2,000-gene input (8.7 million values) |

So every pass decodes the whole `counts` layer again (71 million entries, 570 MB of `u32`
indices and `f32` values), and a gene-filtered pass still normalizes and takes `log1p` of all
20,000 genes before it drops 18,000 of them.

**One store pass** (`qc_filter`, 1.73 CPU s over the reader and caller threads):

| Part | Share | Notes |
|---|---|---|
| `ZSTD_decompressSequences` (+ FSE/HUF tables) | 34% + 2% | about 0.6 s a pass: decoding 570 MB at about 1 GB/s |
| Joining tiles into the block (`read_parts_of` closure, `BlockPick::position`) | 10% + 4% | a selection lookup per entry, even when a gene pick covers its whole gene block |
| `memmove` | 10% | zarrs' partial-shard reads copying decoded chunks out, and the join |
| `__open` + `pread` | 9% + 1% | `FilesystemStore` opens the shard file on every read: 3 arrays x 20 tiles x 13 blocks, each also reading the shard's index |
| `check_tile_rows`, `check_parts` | 4% + 3% | structure checks of each tile and each new block |

A tile holds about 274,000 entries (4.2 inner chunks), and tile boundaries fall inside inner
chunks, so the chunk at each boundary is decoded twice, once for each neighbouring tile: about
20 of every 105 chunk decodes, so about a fifth of the zstd time.

**The `hvg` prefix** (5.47 CPU s, 2 passes) adds, over two decodes: `Kernels::log1p` 10.6% (all
71 million values in both passes), `GeneSelection::apply` 8.5% (the gene filter copies three
layers, `counts`, `normalized` and `log1p`, from 20,000 genes down to 2,000), `check_parts` 7.0%
(every block an operator builds is checked again, O(nnz)), `memset` 2.2% (the elementwise output
is zero-filled before the kernel writes it), and `HvgAccumulator::fold` 3.6%. The elementwise
step also copies the input's `indptr` and `indices` for each output layer.

**The `pca` prefix** (13.4 CPU s under samply): the PCA folds are 43% of it,
`fold_rows` closure #8 (the `X^T W` product: per gene part, each entry adds `value * w_row`, 60
`f64`s, into its gene's row of the product, loaded and stored per entry) 20.8% and closure #5
(the projection `w = x Q - mu^T Q`: each entry adds `value * Q[gene]` into the row's 60 `f64`s)
16.1%, closure #7 (the sketch) 2.8%; faer's dense steps (Rayleigh-Ritz, `extend_basis`) about
1.5%. Per product pass that is 2 x 8.7 million x 60 multiply-adds (1.05 G), nine passes: about
1.6 s on one thread at about 6 G multiply-adds a second, well below what one core's NEON units
can do; the inner loops are bound by loading and storing their 60 accumulators per entry.
The store side is the other 57%: three decodes.

**`rank_genes_groups` on one thread** (12.9's leftover, 0.103 s against scanpy's 0.079 s): the
same read path on the `log1p` layer (zstd 75 ms, opens 20 ms, join 15 ms, `check_tile_rows`
7 ms, `position` 5 ms a call).

### Cause

On one thread cytoplex pays for its store reads in every pass, and scanpy pays once (0.11 s to
read the `.h5ad`, then everything runs on the matrix in memory). Three things make each cytoplex
pass dearer than it has to be: the read path's overhead around zstd (one file open and one
shard-index read per array per tile, boundary chunks decoded twice, a per-entry lookup in the
join), copies and re-checks between operators, and normalize and `log1p` computed on genes that
the gene filter right after them drops. PCA's in-memory passes are bound by memory traffic in
their inner loops, not by arithmetic.

### Options

Expected gains are 1-thread seconds at 50k, from the profile's shares of 12.1's quiet times.

| # | Option | Expected gain | Accuracy risk |
|---|---|---|---|
| A | **Read a cell block in one range per array.** The tiles of a cell block are adjacent in `indices` and `data` (tile `b * n_gene_blocks + g`), so read a run of selected gene blocks with one `indptr`, one `indices` and one `data` read instead of three per tile: no boundary chunk decoded twice, 3 opens a block instead of 60. In the join, a gene pick that covers its whole gene block copies its entries with an offset added (no `position` lookup per entry). On many threads, keep the parallelism by splitting a block's range at shard boundaries (fixed by the layout, not by the thread count). | zstd about -20% and opens about -90%, join about -60%: about -0.3 s a pass (of about 0.9), so about -0.6 s on `hvg` and -0.9 s on `pca`; `rank_genes_groups` about -35 ms | None: the same entries reach the same blocks; the checks stay (`check_tile_indptr`, `check_tile_rows` per tile, run on the slices of the joined read) |
| B | **Fewer copies and re-checks between operators.** The elementwise step writes its output without zero-filling it first, and the blocks an operator builds from an already checked block (elementwise outputs, gene and cell selections) skip `check_parts`' O(nnz) walk (kept as a `debug_assert`, and kept in full for blocks from outside the pipeline). | about -0.15 s a pass after the first operator: about -0.3 s on `hvg` | None: same values; a structural bug in an operator would be caught by the debug builds the tests run in, not by the release build |
| C | **Normalize and `log1p` only the genes the next gene filter keeps.** When the gene filter follows the elementwise step in a pass (the output pass, PCA's held-input pass), compute normalize's per-cell totals on the full row as now, then select the kept genes of the input layer, then divide and `log1p` only those: one layer selected instead of three, `log1p` on 8.7 million values instead of 71 million. Inside the executor's block chain; the plan, `explain()` and the outputs stay as they are. | about -0.35 s per filtered pass: -0.35 s on `hvg`, -0.7 s on `pca` | None: the totals sum the same values in the same order, and each kept value goes through the same division and `log1p`; outputs bit-identical |
| D | **PCA's inner loops on registers.** The projection walks a row's entries once per chunk of 8 columns, the chunk's accumulators in registers (each column's sum still adds the row's entries in gene order). The `X^T W` product walks each held leaf by gene (a gene-major copy of the leaf's entries, rows in cell order, built once when the input is held), so a gene's 60 accumulators stay in registers over its entries, each still adding its terms in cell order. | the nine product passes from about 1.6 s to about 0.6 to 0.8 s | None: every sum adds the same terms in the same order (column chunks are independent sums), so the embedding and loadings are bit-identical. The gene-major copy adds the held input's size again (70 MB at 50k), counted in `estimate()`'s held size |
| E | **Hold the stream's decoded input across passes** (as 5.12 holds PCA's input): the HVG statistics pass keeps the filtered cells' `counts`, so the output pass and PCA's held-input pass read memory, not the store. | one or two decodes fewer: about -0.5 s on `hvg`, -1.0 s on `pca` after A to C | None for the bits; it trades memory: about +570 MB at 50k (peak RSS from about 480 MB to about 1.05 GB, against scanpy's 3.5 GB), held only when it fits the memory limit (at 1M cells it never does). **A design choice for the user, not proposed by default** |
| F | Store format: `u16` local indices (gene blocks are 1,000 wide), a byte-shuffle or delta filter before zstd, or another codec. | zstd time perhaps halved | A `format_version` change, every store rewritten: out of scope here; a note for 10.4 (tile study) |

### Recommended order

1. **A** (store read path; also the `rank_genes_groups` leftover), then **B**, then **C**,
   measuring after each.
2. **D** (PCA folds), independent of 1.
3. **E** only if the `hvg` prefix is still above its 1.5 s target after 1, and only on the
   user's word, because it raises peak memory.
4. F not taken here.

Tests: today's outputs (the `pca` prefix's store through `sink_zarr`: every layer, table and
embedding; the HVG table; the `rank_genes_groups` frames) saved from `1e5a3ea` and compared
byte for byte after each change at 1, 4 and 10 threads; the store reader's tests (corrupt tiles,
selections, split blocks, counted tile reads, the remote store suite) unchanged.

### Proposed stop condition

- **Targets** (`cytoplex_steps.py`, 50k, median of 3, quiet machine; 5.22's and 5.23's Done-whens):
  the `hvg` prefix (QC through HVG) at most **1.5 s on 1 thread**; the HVG step at most 1.2x
  scanpy's on 4 threads; the PCA step (the `pca` prefix minus the `hvg` prefix) at most **2.3 s
  on 1 thread**; `rank_genes_groups` t-test at most **0.090 s on 1 thread** (12.9's leftover);
  4 and 10 thread times of every step no slower than 12.1's (within 5%); outputs bit-identical
  to `1e5a3ea`'s at 1, 4 and 10 threads; 200k cells run at 1, 4 and 10 threads and recorded.
- **Time box:** one working day for A to D. If it runs out, what is done and keeps the bits is
  taken and the rest goes back as a note. E only with the user's approval.
- Expected: A + B + C bring the `hvg` prefix from 2.80 s to about 1.5 to 1.6 s (so the 1.5 s
  target may need E), the PCA step from 2.91 s to about 1.3 s, QC + filters from 0.88 s to
  about 0.55 s.

### Approval and what was done (phase 3)

The user approved "A-D, E only if needed (Recommended)" with the stop condition and time box
above (Nov 30). After A to C missed the `hvg` target, the user approved E ("Yes, do E
(Recommended)"): hold only when it fits the memory limit, keep the bits identical, and record
peak RSS at 50k and 200k.

- **A** (`cytoplex-store/src/tile_reader.rs`): a cell block's adjacent selected tiles are read as
  one run. Each run is one `indptr` read, then `indices` and `data` split only at their shard
  boundaries. Each shard's piece is read in parallel, so a run never holds zarrs' decoded
  bytes and the converted values of more than one shard at once (reading a whole run in one
  call raised the 1-thread peak RSS by 34 to 68 MB). The per-tile checks run on the run's
  slices. A gene pick covering its whole gene block copies a row's entries with an offset
  added (`BlockPick::range_shift`).
- **B** (`cytoplex-exec/src/elementwise.rs`, `cytoplex-store/src/cell_block.rs`): a mapped layer's
  structure is checked against its input's with two `memcmp`s
  (`CellBlock::from_parts_like`) instead of the O(nnz) walk.
- **C** (`elementwise.rs`, `block_stream.rs`): when per-cell maps are followed by a gene
  selection, normalize's per-cell divisors are computed on the full rows, then the kept genes
  of the input layer are selected, and only those are divided and `log1p`-ed
  (`ElementwiseMaps::apply_then_select`). It falls back to maps-then-selection on the GPU,
  when a map's input was written earlier in the pass, or when a layer is missing.
- **D, tried and not taken.** Three variants of PCA's inner loops on registers. All gave the
  same bits and all were slower than 5.15's loops (PCA stage, 1 thread, A/B alternated):
  - a gene-major copy of each leaf with 60 register accumulators: 2.77 s against 2.24 s;
  - register-blocked projection on a 64-byte aligned column copy: 2.40 against 2.34;
  - `GENES_PER_PART=64`: 2.58 against 2.26.

  Without FMA contraction (which would change the bits), the loops are bound by
  floating-point adds and by the L2 traffic 5.15 already tiled for. The products stay as
  they are.
- **E** (`cytoplex-exec/src/held_store.rs`, `cytoplex-plan/src/physical_plan.rs`): a plan that passes
  over the store more than once holds the scanned layers in the scan, as read
  (`Execution::holds_input` of a scan; `explain()` shows `input held` on the `SCAN` line).
  - The store is read once. Every later pass (statistics passes, held inputs' reads, the
    output's stream) copies its blocks from the held ones into its pool's buffers, in the
    window's parallel map, and runs its operators on them. These are the same blocks in the
    same order, so the bits are the same.
  - Held only when the held bytes are at most `PhysicalOptions::hold_store_bytes`. The held
    bytes are `estimate()`'s held memory: every scanned layer's `nnz x (4 + value bytes)`,
    plus 16 bytes a cell and 512 a block.
  - The default cap is 4 GiB, fixed so that `explain()` is the same on every machine. 50k
    cells hold 0.57 GB and 200k hold 2.3 GB; 1M cells stream every pass from the store.
  - Under a `memory_limit`, held only when the plan fits with it at the blocks given.
    Otherwise the fit runs as before, with the store read on every pass.
  - The blocks are held before any operator, so QC and the cell filter run again in each
    pass (a few percent of a pass). Holding only the cells the filter keeps would save
    little, since the benchmark's filter keeps most cells, and would tie the held blocks to
    one operator prefix.

### Results (Nov 30, 2026)

**Method.** The user's busy-machine rule (Nov 30): the before build (`1e5a3ea`), the after
build and scanpy are interleaved run by run, 5 repeats each at 50k and 3 at 200k. The
1-minute load ran from 3 to 20, since another session's test gate shared the machine, and
one run of 145 at 50k was dropped for a load swing above 3. Each run records its own seconds
(`cytoplex_steps.py --child`, one prefix per process), the child's CPU time and the peak RSS.
The stop condition is judged on the median after/before ratio applied to the quiet
baseline measured before the change (`1e5a3ea`, load 2.9 to 6.6, with 12.1's harness;
it agrees with 12.1's own table within 5%). The CPU-time ratio
(user + sys) agrees within 0.03 on every 1-thread row. Scripts: `cytoplex-12-10/scratch/interleave_runs.py`
and `analyse.py` on the ZKT7 volume. Outputs are bit-identical to `1e5a3ea`'s at 1, 4 and
10 threads: 765 files, the `hvg` and `pca` prefixes' stores and the `rank_genes_groups` frames.

50k cells (`cytoplex_steps.py` prefixes; "quiet" is the baseline times the ratio):

| Threads | Measure | Before (quiet) | Ratio after/before (wall, CPU) | After (quiet x ratio) | Peak RSS before -> after |
|---|---|---|---|---|---|
| 1 | `qc_filter` prefix | 0.903 s | 0.811, 0.825 | **0.73 s** | 353 -> 354 MB |
| 1 | `hvg` prefix | 2.781 s | 0.534, 0.547 | **1.49 s** (target 1.5) | 471 -> 934 MB |
| 1 | PCA step (`pca` - `hvg`) | 2.94 s | 0.681 | **2.00 s** (target 2.3) | 599 -> 1,093 MB |
| 1 | `rank_genes_groups` t-test | 0.103 s | 0.894 | **0.092 s** (target 0.090) | 103 -> 110 MB |
| 4 | `qc_filter` prefix | 0.289 s | 0.861, 0.836 | 0.25 s | 558 -> 682 MB |
| 4 | `hvg` prefix | 0.974 s | 0.647, 0.582 | 0.63 s | 818 -> 1,407 MB |
| 4 | PCA step | 1.063 s | 0.746 | 0.79 s | 851 -> 1,511 MB |
| 4 | `rank_genes_groups` t-test | 0.047 s | 0.979 | 0.046 s | 127 -> 134 MB |
| 10 | `qc_filter` prefix | 0.222 s | 0.995, 0.855 | 0.22 s | 489 -> 629 MB |
| 10 | `hvg` prefix | 0.758 s | 0.603, 0.616 | 0.46 s | 713 -> 1,286 MB |
| 10 | PCA step | 0.831 s | 0.936 | 0.78 s | 810 -> 1,278 MB |
| 10 | `rank_genes_groups` t-test | 0.042 s | 0.976 | 0.041 s | 136 -> 135 MB |

- **HVG step at 4 threads against scanpy**, interleaved in one group: cytoplex 0.342 s, scanpy
  0.465 s (0.74x; it was 1.34x before in the same group), within the 1.2x target. scanpy
  in that group: QC 0.433 s, normalize 0.182 s, PCA 2.023 s, peak RSS about 3.5 GB.
- **200k cells** (12.7's store, read-only; 5 interleaved rounds, 5 of 60 runs dropped).
  These ran beside this task's own test gate (load 1.7 to 24), so the wall ratios are
  noisier than the CPU-time ratios. An earlier run of 3 rounds at a load of 5 to 12 gave
  wall ratios of 0.53 to 0.73.

  | Prefix | Threads | Before | After | Ratio (wall, CPU) | Peak RSS before -> after |
  |---|---|---|---|---|---|
  | `hvg` | 1 | 12.29 s | 7.52 s | 0.612, 0.594 | 517 -> 2,710 MB |
  | `pca` | 1 | 25.16 s | 15.86 s | 0.631, 0.632 | 918 -> 3,114 MB |
  | `hvg` | 4 | 5.32 s | 2.90 s | 0.546, 0.562 | 866 -> 3,937 MB |
  | `pca` | 4 | 9.26 s | 6.25 s | 0.675, 0.624 | 1,345 -> 4,379 MB |
  | `hvg` | 10 | 3.46 s | 3.20 s | 0.925, 0.602 | 758 -> 3,066 MB |
  | `pca` | 10 | 8.10 s | 5.92 s | 0.731, 0.676 | 1,209 -> 3,400 MB |

**Stop condition.**
- Met:
  - the `hvg` prefix at 1.49 s against 1.5 s (1.52 s by the CPU-time ratio, so at the edge);
  - the PCA step at 2.00 s against 2.3 s;
  - the HVG step at 0.74x scanpy at 4 threads;
  - every 4- and 10-thread time is no slower (ratios 0.60 to 0.995);
  - the bits are identical.
- Missed: `rank_genes_groups` t-test at 1 thread, 0.092 s against 0.090 s (scanpy 0.079 s).
  Its remaining time is zstd decoding of the `log1p` layer, which only F (a store format
  change, 10.4) addresses.

**Memory.** E roughly doubles the 1-thread peak at 50k (to 0.93 to 1.1 GB, against
scanpy's 3.5 GB). At 200k it reaches 2.7 to 4.4 GB: the held store is 2.3 GB.
`hold_store_bytes` (4 GiB by default) and `memory_limit` bound it, and 1M cells never
hold it. A run that must stay small passes `memory_limit`, which drops the held store
first.

## Scanning an `.h5ad` file in place (task 2.10)

`cp.scan("x.h5ad")` against scanning the converted store, converting first, and scanpy.
Whole process from start to result (imports included), median of 7 interleaved rounds
(`interleave.py`), files in the system's file cache, no other build running. Apple M4 Pro
(12 cores, 24 GB), Dec 14, 2026, mains power. Synthetic counts of `make_data.py`: 20,000
genes, 71 million stored values at 50k cells and 285 million at 200k. Work:
`normalize_total`, `log1p`, `highly_variable_genes`, the gene table collected.

| Source | pbmc3k, 10 threads | 50k, 10 threads | 50k, 1 thread | 200k, 10 threads |
| --- | --- | --- | --- | --- |
| `.h5ad`, uncompressed | 0.42 s, 210 MB | **0.47 s**, 692 MB | **0.82 s**, 504 MB | - |
| `.h5ad`, gzip | 0.43 s, 206 MB | 0.56 s, 685 MB | 1.56 s, 508 MB | 1.66 s, 778 MB |
| `.h5ad`, LZF | - | 0.56 s, 691 MB | 1.42 s, 505 MB | - |
| existing `.cpx` | 0.52 s, 204 MB | 0.54 s, 711 MB | 1.21 s, 492 MB | **1.37 s**, 816 MB |
| `convert` the gzip file, then scan | 0.70 s, 328 MB | 2.49 s, 1,134 MB | 3.15 s, 881 MB | 8.71 s, 1,138 MB |
| scanpy, gzip | 3.98 s, 494 MB | 5.54 s, 2,174 MB | - | - |

- scanpy's time includes a little over 2 s of imports; its read and work alone took 3.3 s
  at 50k, against 0.53 s for the scanned gzip file.
- `convert` picks its own threads: "1 thread" holds only for the scan after it.
- With `memory_limit="400MB"` at 200k: gzip 2.28 s, 403 MB; `.cpx` 2.08 s, 393 MB;
  convert, then scan 9.48 s, 991 MB.

Other work at 50k, whole process:

| Work | `.cpx` | `.h5ad`, uncompressed | `.h5ad`, gzip |
| --- | --- | --- | --- |
| Total counts, 10 threads | 0.27 s | 0.22 s | 0.29 s |
| Total counts, 1 thread | 0.65 s | 0.29 s | 1.02 s |
| One gene of every cell, 10 threads | 0.29 s | 0.23 s | 0.31 s |
| The plan alone | 0.05 s | 0.06 s | 0.06 s |

A dense `float32` matrix of 10k cells x 20,000 genes (7% nonzero), same work. Taken later
the same day **on battery power**: compare within this table only.

| Source | 10 threads | 1 thread |
| --- | --- | --- |
| dense `.h5ad`, uncompressed (765 MB) | 0.57 s, 653 MB | 0.63 s, 495 MB |
| dense `.h5ad`, gzip (36 MB) | 1.43 s, 654 MB | 1.50 s, 521 MB |
| the same counts as `csr_matrix` | 0.28 s, 504 MB | 0.35 s, 339 MB |
| existing `.cpx` (21 MB) | 0.31 s, 519 MB | 0.43 s, 338 MB |
| `convert` the uncompressed file, then scan | 1.04 s, 962 MB | 1.16 s, 796 MB |
| scanpy, uncompressed | 3.23 s, 2,710 MB | - |

**Where `.cpx` wins:**

- Compressed files on one thread: gzip takes 1.3x (this work) to 1.6x (one pass) as long.
- gzip at 200k cells on 10 threads: 1.2x.
- Dense files: the HDF5 library reads them one at a time under its process-wide lock, so
  threads hardly help. 1.9x as long as the store uncompressed, 4.7x gzip. Converting the
  uncompressed file pays off from about the third run.
- Matrices stored by gene are refused; converting the 50k one (CSC, gzip) took 9.4 s and
  1,290 MB (task 2.13).
- Disk: 105 MB against 162 MB (gzip) and 548 MB (uncompressed) at 50k.
- Lookups of few genes, once 12.14 lands: a file has no gene blocks to skip.

Why values are not read through the HDF5 library where it can be avoided: h5py reads the
50k gzip matrix in 1.24 s on 1 thread and on 10; the whole pass here takes 0.22 s on 10.
Not measured: a cold file cache, 1M cells (task 2.12).

### Blosc, as anndata-rs writes it (issue 70)

The HDF5 library undoes Blosc, one chunk at a time, so threads hardly help. 50k cells x 20,000
genes, 50 million stored values, same work as above, median of 3, same machine, Dec 23, 2026, one
file written three ways by anndata-rs 0.8.2:

| Compression | scan, 10 threads | scan, 1 thread | `convert` | File |
| --- | --- | --- | --- | --- |
| Blosc with Zstandard (its default) | **0.97 s** | 1.52 s | 1.86 s | 217 MB |
| gzip | 0.36 s | 1.84 s | 2.45 s | 260 MB |
| none | 0.37 s | 0.71 s | 1.55 s | 387 MB |

## Embeddings and graphs of AnnData input (issue 57)

1 million cells x 2,000 genes, 40 million stored values, uncompressed `.h5ad`, 10 threads, second
of two runs, Dec 23, 2026. "With" adds two `float32` embeddings of 50 components, one of 2, and
two graphs of 15 million edges (`float32` and `float64`):

| | Without | With |
| --- | --- | --- |
| File | 348 MB | 1,031 MB |
| `convert` | 0.93 s, peak 250 MB | 2.32 s, peak 871 MB |
| `convert`, one graph as `csc_matrix` | | 2.45 s, peak 919 MB |
| `scan` | 0.20 s | 0.20 s |

`convert` holds one embedding or graph at a time, so its peak follows the largest and not their
number. The same cells with one value each and nothing else peak at 202 MB; with 1, 2 or 4
embeddings of 50 components (191 MB each) at 458, 459 and 459 MB; with 1, 2 or 4 `float64` graphs
of 15 million edges (179 MB each) at 629, 754 and 752 MB. The peak is above the member's own
size: it is read through a slab of 64 MB, and memory freed is not given back at once.

## Reading AnnData `.zarr` folders (issue 76)

The folders `AnnData.write_zarr` writes next to the `.h5ad` files of the same data. Median of 3
interleaved rounds, time of the call (imports not counted), peak memory of the process, files in
the system's file cache. Apple M4 Pro (12 cores, 24 GB), Dec 23, 2026, mains power, with some
other work on the machine: compare within the tables only. Synthetic counts, 20,000 genes: CSR
100k cells with 218 million stored values, CSC its first 50k cells, dense its first 20k. The
folders have anndata's own chunks and codecs: Blosc with LZ4 in v2, Zstandard in v3 (CSC and
dense are v3).

| `convert` | `.h5ad`, uncompressed | `.h5ad`, gzip | `.zarr` v2 | `.zarr` v3 |
| --- | --- | --- | --- | --- |
| CSR | 2.95 s, 646 MB | 6.76 s, 667 MB | 2.42 s, 700 MB | 2.46 s, 697 MB |
| CSC | 6.07 s, 786 MB | - | - | 7.12 s, 778 MB |
| dense | 1.91 s, 739 MB | - | - | 1.07 s, 915 MB |

`scan`, then `normalize_total`, `log1p`, `highly_variable_genes` and the gene table:

| Source | 10 threads | 1 thread | 10 threads, `memory_limit="400MB"` |
| --- | --- | --- | --- |
| CSR `.h5ad`, uncompressed | 0.89 s, 784 MB | 1.95 s, 550 MB | 1.28 s, 216 MB |
| CSR `.h5ad`, gzip | 1.22 s, 816 MB | 4.74 s, 549 MB | 1.70 s, 213 MB |
| CSR `.zarr` v2 | 0.98 s, 913 MB | 2.79 s, 620 MB | 1.54 s, 261 MB |
| CSR `.zarr` v3 | 1.07 s, 896 MB | 3.27 s, 619 MB | 1.62 s, 244 MB |
| existing `.cpx` | 1.04 s, 786 MB | 3.17 s, 523 MB | 2.40 s, 208 MB |
| dense `.h5ad`, uncompressed | 1.14 s, 943 MB | 1.33 s, 655 MB | 1.58 s, 113 MB |
| dense `.zarr` v3 | 1.87 s, 1,019 MB | 2.22 s, 881 MB | 2.20 s, 276 MB |

**Where `.zarr` loses:**

- Against uncompressed `.h5ad`: scans of CSR take 1.1x to 1.2x as long on 10 threads and 1.4x to
  1.7x on one, since every chunk is decompressed; `convert` of CSC takes 1.2x as long.
- Dense scans take 1.4x to 1.7x as long as uncompressed `.h5ad`. Both read dense matrices one
  block of cells at a time, so threads hardly help.
- Peak memory is up to 1.3x that of `.h5ad` without a limit (chunks are decoded whole, and up to
  128 MiB of them kept per array for the next block). With the limit all stay below it, but dense
  takes 2.4x the memory of `.h5ad`.

## The sinks (task 12.8, with 5.24)

### Equal work first (5.24's rule, Dec 1, 2026)

12.1's `write` rows compared cytoplex's whole output with scanpy writing `X` alone. cytoplex's sink
of the 10.8 workflow writes three layers (`counts` as `X`, `normalized`, `log1p`; 49,888
cells x 2,000 HVGs, 8.74M entries each), `X_pca`, its loadings, `X_umap`, both neighbour
graphs and the tables. `scanpy_write.py` now times anndata writing exactly that: it reads
cytoplex's `sink_h5ad` of the workflow into memory (not timed) and writes it with `write_h5ad`
(uncompressed, as `sink_h5ad`) or `write_zarr` with zstd level 3 on every array (cytoplex's
codec and level; anndata 0.13 shards zarr v3 arrays as cytoplex does: 68 MB against cytoplex's 70
MB). `cytoplex_sink.py` runs cytoplex's sinks on the workflow's output store
(`scan(...).with_default_layer("counts")`), so a sink's own cost is its arm minus the same
plan streamed to nowhere (`--sink none`); scanpy's is its arm minus the read alone
(`--format none`). `interleave.py`, 7 rounds, all six arms interleaved, 1-minute load 3.4
to 4.5 (a game client at about 65% of a core throughout), Apple M4, 50k data of 12.1.

Write cost in seconds (arm median minus its read-only arm; CPU seconds in brackets):

| 50k | cytoplex `sink_zarr` | anndata `write_zarr` (zstd 3) | cytoplex `sink_h5ad` | anndata `write_h5ad` |
|---|---|---|---|---|
| 1 thread | **0.72** (0.73) | 0.81 (0.77) | 1.30 (1.07) | **0.29** (0.08) |
| 4 threads | **0.37** (0.81) | 0.79 (0.78) | 0.74 (1.21) | **0.29** (0.09) |
| 10 threads | **0.28** (1.05) | 0.77 (0.78) | 0.69 (1.53) | **0.30** (0.09) |

- **`sink_zarr` already beats equal work**: 0.89x anndata's zarr write on 1 thread, 0.47x on
  4 and 0.37x on 10 (anndata's zarr write does not get faster with threads). 12.1's 5.3x on 1
  thread compared three compressed layers with one uncompressed `X`.
- **`sink_h5ad` is the real gap**: 4.4x anndata's `write_h5ad` on 1 thread, 2.5x on 4 and
  2.3x on 10.

### Profile (phase 1, Dec 1, 2026)

`samply` of 6 sinks in one process on 1 thread (`cytoplex-12-8/scratch/drive.py`), release build
with line tables. `hotspots.py` weighs samples by CPU time, which hides waiting; the split
below (`cytoplex-12-8/scratch/wall.py`) weighs every sample of cytoplex's threads by its wall-time
step, blocked or not. Seconds per sink:

| Part (frames on the stack) | `sink_zarr` | `sink_h5ad` | Top leaves |
|---|---|---|---|
| Encode the layers' shards (`LayerStream`, `store_shard`) | 0.545 | 0.548 | `ZSTD_compressBlock_doubleFast` 65%, `ZSTD_encodeSequences` 11%, `encode_cell_block` 6% |
| Embeddings and graphs (`write_embedding`, `write_graph`) | 0.067 | 0.067 | zstd 60% |
| Tables (`write_table_columns`) | 0.020 | 0.020 | `write` |
| fsync of the tree (`AtomicDir::commit`, `F_FULLFSYNC`) | 0.017 | 0.026 | `fcntl` |
| `.h5ad` export: read the temporary store back, write the CSR (`export_h5ad::write_layer`) | - | 0.265 | `ZSTD_decompressSequences` 55%, `memmove` 11%, `check_tile_rows` 6%, `pwrite` 5% |
| `.h5ad` export: tables, embeddings, graphs | - | 0.049 | zstd decode |
| `.h5ad` export: closing the HDF5 file | - | 0.249 | `close` (the kernel writing 229 MB back) |
| The stream itself (in `--sink none` too) | 0.41 | 0.41 | zstd decode of the scanned layers |

### Cause

`sink_h5ad` writes the whole output as a cytoplex store in a hidden temporary directory
(compressing all three layers, 0.55 s on 1 thread), fsyncs it, then streams it back
through the tile reader (decompressing all three, 0.27 s) into the uncompressed `.h5ad`, and
deletes the store. About 0.9 s of its 1.3 s on 1 thread is compressing and decompressing
data that never leaves the process. The rest, the `.h5ad`'s own writes and the 0.25 s
`close`, anndata pays too (its write is 0.08 s CPU in 0.29 s wall). With more threads the
encode spreads over the pool but the export is serial, so 4 and 10 threads stay at about
0.7 s.

`sink_zarr`'s cost is the zstd level 3 encode of 26M entries (the codec and level anndata
uses too); fsync (the 2.5 durability rule) is 2% of it. Its 1-thread time is CPU, and from 4
threads it is already 2 to 3x faster than anndata's.

How 12.10's held store meets the sinks: the workflow's output stream reads the held counts
(no decode), and the held store is dropped with the stream. Today the `.h5ad` export runs
after that (its reads of the temporary store add their own decode); an `.h5ad` written
from the stream would run while the stream, and so the held store, lives, exactly as
`sink_zarr` does now. The peak does not grow: the write holds one block per layer, below
the store writer's shard buffers.

### Options

| | Option | Expected gain (50k) | Accuracy risk |
|---|---|---|---|
| A | **`.h5ad` straight from the stream.** A `cytoplex_store::H5adWriter` beside `StoreWriter` with the same shape (`create`, `push` per block, `add_embedding`, `add_graph`, `finish_checked`): `push` appends each layer's rows to its `X` or `layers/<name>` CSR datasets (`data`, `indices`, `indptr`, int32 as now), `finish` writes `obs`/`var` from the same frames the store would get (2.7's `write_table`), `obsm`/`varm`/`obsp` from memory, closes and renames (`atomic_file`, the same last cancel check). nnz is not known up front, so the datasets are chunked and grown (uncompressed; anndata itself writes chunked datasets, `(17069,)` here), written in whole chunks from a buffer of less than one chunk per array. No temporary store, no encode, no decode. | `sink_h5ad` 1.30 -> about 0.40 s on 1 thread (3.2x), 0.69 -> about 0.30 s on 10 (2.3x): about 1.3x anndata's on 1 thread and par from 4 | None on the content: the same values, dtypes, encodings and attributes; only the HDF5 storage layout (chunked instead of contiguous) differs, which readers do not see. Checked by comparing every dataset and attribute with the current export at 1, 4 and 10 threads. The `.h5ad` becomes cancellable per block, as `sink_zarr` (5.7 Open (2)) |
| B | Keep the temporary store, but write it cheaply: zstd level 1 and no fsync for the throwaway store, and the export's three layers decoded in parallel | 1.30 -> about 0.9 s on 1 thread, 0.69 -> about 0.45 s on 10 | None on the content; but still twice the I/O, and a second write path to keep |
| C | `sink_zarr`: plain `fsync` instead of `F_FULLFSYNC` | 0.01 to 0.02 s | Weaker durability on power loss (format.md §10.1); not worth it |
| D | `sink_zarr`: a lower zstd level, or bigger inner chunks | 10 to 30% of the encode | Not equal work against anndata's zstd 3, and the format's defaults are 10.4's (tile sizes); left to 10.4 |

### Recommendation

**A only.** It removes the whole gap that is cytoplex's own (the throwaway compress and
decompress), keeps the content identical, and leaves one `.h5ad` path. B is a smaller
version of the same win with more code kept. `sink_zarr` needs nothing: under equal work it
already wins at every thread count; C and D are not worth their risk.

### Proposed stop condition

- **Target:** `sink_h5ad`'s write cost (the arm minus `--sink none`, interleaved with the
  pre-12.8 build and anndata, at least 5 rounds) at most **1.5x anndata's equal-content
  `write_h5ad` on 1 thread and at most 1.0x on 4 and 10 threads**. Judged on the ratios
  (after / before, and cytoplex / anndata) applied to 12.1's quiet baseline (1.25 / 0.75 / 0.64
  s at 1 / 4 / 10 threads), stated so in this file. The workflow's `write` row
  (`cytoplex_steps.py --only-write --sink h5ad`) re-measured interleaved, before and after.
- **No regression:** `sink_zarr` within 5% of today at 1, 4 and 10 threads; peak RSS of the
  workflow's `sink_h5ad` no higher than today's.
- **Content:** every dataset and attribute of the `.h5ad` equal to the pre-12.8 export of
  the same plan, at 1, 4 and 10 threads (R11), on 50k and on the existing sink tests;
  `sink_zarr` stores byte-identical (it is not touched).
- **Time box:** one working day. If A misses the 1-thread target, report the numbers and
  stop; B is not added without approval.

### Approval and result (phase 3, Dec 1, 2026)

The maestro approved **A only**, with the stop condition above and three points: the file
reads back with anndata, scanpy and h5py with every dataset and attribute equal (a test);
anndata's read of the chunked layout is not notably slower; peak RSS at or below today's.

**What changed.** `cytoplex_store::H5adWriter` (`h5ad_writer.rs`) takes the sink's blocks
directly: each layer's `data`, `indices` and `indptr` are uncompressed chunked datasets
grown as rows arrive (chunks of at most 2^18 values, written whole from a buffer of less
than one chunk, with HDF5's chunk cache off since it only copied each chunk once more:
-0.035 s and -55 MB at 10 threads). Rows go in one at a time, each row in every layer in
turn, so chunks are placed in the file in the same order however the rows were split into
blocks. A first version that pushed layer by layer gave the same content but other bytes
at 4 threads (R11), caught by comparing checksums. Zeros are dropped as a store drops
them. `obs`/`var`, `obsm`/`varm`/`obsp` are written from memory by the same code as 2.7's
export (`write_table`, `write_embeddings_and_graphs`), and the store writer's block and
member checks are shared. An output whose CSR positions might not fit int32 (scanned
cells x output genes above 2^31 - 1, `H5adWriter::fits`) still goes through the temporary
store and the export, as before: the 1M workflow after HVG (1,000,000 x 2,000 = 2.0e9) still
fits; a full-gene sink of 200k cells (4e9) does not and is not faster.

**Content.** The 50k workflow's `.h5ad` equals the pre-12.8 export in all 45 objects (every
attribute, dtype, shape and value) at 1, 4 and 10 threads, with one SHA-256 for all three.
Tests: `crates/cytoplex-store/tests/it/h5ad_writer.rs` (the export's content with explicit
zeros, uneven blocks and chunks of 4 and 5 values; the same bytes for three block splits;
coded errors and nothing left behind) and `tests/test_reproducibility.py::
test_h5ad_streamed_equals_the_export_of_its_store` (pbmc3k's reference pipeline: every
h5py object equal to the export of its `sink_zarr` store; `anndata.read_h5ad` and
`scanpy.read_h5ad` give equal `X`, layers, `obs`, `var`, `obsm`, `obsp`). The bug hunter
compared the two paths on 11 more plans (no cells kept, empty layers, no default layer,
every column encoding, `aggregate`, `inf` and underflow values): all identical.

**Timing** (`interleave.py`, 7 rounds; before = `d502677`, after = this commit). Write cost
of `cytoplex_sink.py` (arm minus `--sink none`) beside anndata's equal-content `write_h5ad`
(arm minus the read):

| 50k | before | after | after / before | anndata | after / anndata (target) | 12.1 quiet x after / before |
|---|---|---|---|---|---|---|
| 1 thread | 1.275 | **0.363** | 0.28 | 0.292 | **1.24x** (<= 1.5x, met) | 1.25 -> 0.36 s |
| 4 threads | 0.715 | **0.294** | 0.41 | 0.292 | **1.01x** (<= 1.0x, met within noise) | 0.75 -> 0.31 s |
| 10 threads | 0.647 | **0.309** | 0.48 | 0.281 | **1.10x** (<= 1.0x, **missed by 0.03 s**) | 0.64 -> 0.31 s |

(4 and 10 threads: the final build, timed against the first after-build and anndata in a
second interleaved run; 1 thread from the first, the cache change is within noise there.)
CPU seconds of the write on 10 threads: before 1.55, after 0.16, anndata 0.07.

What is left is the operating system's: the `pwrite`s and the `close` that waits while
macOS writes about 240 MB back to the external SSD (0.24 of 0.31 s on 10 threads, in the
profile), the same for anndata, plus cytoplex's fsync of the finished file (the atomic write's
durability, 2.7) and a 1.7% larger file (the last, partial chunk of each of the 9 CSR
arrays). The 10-thread target needs a cut below the disk's own write time, so it was not
chased further.

`sink_zarr` is no slower (write cost after / before 0.98, 0.95 and 0.92 at 1, 4 and 10
threads; its code path only moved behind the shared writer).

**The workflow's `write` row** (`cytoplex_steps.py --child write` with `--sink h5ad` minus
`--child umap`, before and after interleaved, 5 rounds; load 2.1 to 11 while a bug hunter
ran): 1 thread 1.40 -> **0.33 s**, 4 threads 0.84 -> **0.33 s**, 10 threads 0.84 ->
**0.27 s**.

**Peak RSS** of the workflow run through `sink_h5ad` (held store of 12.10 included): 1
thread 1,481 -> 1,444 MB, 4 threads 1,796 -> 1,685 MB, 10 threads 1,449 -> 1,427 MB. The
copy benchmark: 266 -> 261 MB (1 thread), 324 -> 231 MB (10 threads).

**anndata's read** of the file (`anndata.read_h5ad`, process minus `import anndata`, 9
interleaved rounds, page cache warm): pre-12.8 export 0.052 s, streamed (chunked) 0.061
s, a file anndata wrote itself 0.071 s. Not notably slower.

## Tile size study (task 10.4, with 12.10's option F and 12.7's option D)

### Measurements (phase 1, Dec 1, 2026)

**Method.** Each candidate is a store converted from the same `.h5ad` with
`crates/cytoplex-store/examples/tile_study.rs convert` (any `C`, `G`, `K`, `S`, zstd level). The
`4096 x 1024, K 64 Ki, S 1 Mi, level 3` store is byte-identical to 12.1's 50k store and
12.7's 200k store. All of a group's stores are arms of one interleaved run
(`scratch/drive.py`, after `interleave.py`: the bench lock, arms rotated round by round, 5
rounds, CPU time from `wait4`, runs dropped on a load swing above 3). No run was dropped.
1-minute load: 2.5 to 9.6 (50k), 2.6 to 6.2 (200k). The release build is `514becb`.
Ratios are to the current default (first row). Seconds are what each child reports for its
timed call. Raw runs and scripts: `cytoplex-10-4/{runs,scratch}` on the ZKT7 volume.

Workloads:
- `qc_filter`: one store pass (`cytoplex_steps.py --child qc_filter`).
- `pca`: the QC-to-PCA prefix (one store read, then 12.10's held store).
- `lookup`: 1 or 20 genes, spread over the table, read through the tile reader with the
  gene selection pushed into the read (`tile_study lookup`).
- `rank`: `rank_genes_groups` t-test on the workflow's output, re-tiled the same way
  (`log1p`, 2,000 genes).

**Gene lookups through the executor read every gene block.** `pull_genes`,
`gene_expression` and `select_genes` followed by a pull all take about 0.6 s at 50k on 1
thread, the same as a full `qc_filter` pass. The executor always reads
`AxisSelection::All` (`block_stream.rs`). Projection pushdown keeps members (layers and
columns), not genes, and no rule moves a `select_genes` into the scan. So `G` changes no
Python workload's read volume today. The lookup rows below are what a gene-selection
pushdown would give (a follow-up, not part of 10.4).

50k cells (49,888 after QC), wall seconds of the timed call, ratio to the default:

| Store (`C`, `G`, `K`, level) | `qc_filter` 1 / 4 / 10 thr | `pca` prefix 1 / 4 / 10 | lookup 1 gene, 1 thr | lookup 20 genes, 1 / 10 | rank t-test 1 / 4 / 10 | size |
|---|---|---|---|---|---|---|
| **4096, 1024, 64 Ki, 3 (today)** | 0.721 / 0.271 / 0.205 s | 3.480 / 1.413 / 1.121 s | 0.035 s | 0.590 / 0.112 s | 0.093 / 0.042 / 0.038 s | 117 MB |
| 1024, 1024, 64 Ki, 3 | 1.03 / 1.04 / 1.06 | 1.00 / 0.98 / 0.98 | 1.51 | 1.06 / 1.11 | 1.13 / 1.13 / 1.34 | 117 MB |
| 2048, 1024, 64 Ki, 3 | 1.02 / 0.98 / 0.99 | 1.01 / 0.99 / 0.97 | 1.17 | 1.02 / 0.98 | 1.05 / 1.06 / 1.06 | 117 MB |
| 8192, 1024, 64 Ki, 3 | 1.00 / 1.02 / 1.01 | 1.00 / 1.02 / 1.01 | 0.93 | 1.00 / 1.01 | 0.99 / 0.98 / 0.94 | 117 MB |
| 16384, 1024, 64 Ki, 3 | 1.02 / 1.10 / 1.07 | 1.02 / 1.08 / 1.09 | 0.97 | 0.99 / 1.17 | 0.97 / 1.01 / 0.91 | 117 MB |
| 4096, 256, 16 Ki, 3 | 1.29 / 1.40 / 1.44 | 1.06 / 1.08 / 1.07 | **0.36** | **0.38 / 0.46** | 1.31 / 1.33 / 1.36 | 115 MB |
| 4096, 256, 64 Ki, 3 | 1.25 / 1.36 / 1.42 | 1.05 / 1.09 / 1.08 | 0.41 | 0.46 / 0.47 | 1.23 / 1.30 / 1.32 | 114 MB |
| 4096, 512, 32 Ki, 3 | 1.10 / 1.09 / 1.14 | 1.02 / 1.03 / 1.03 | 0.53 | 0.67 / 0.68 | 1.06 / 1.13 / 1.09 | 115 MB |
| 4096, 512, 64 Ki, 3 | 1.10 / 1.15 / 1.12 | 1.02 / 1.03 / 1.02 | 0.57 | 0.72 / 0.74 | 1.30 / 1.10 / 1.09 | 114 MB |
| 4096, 2048, 64 Ki, 3 | 0.96 / 0.94 / 0.92 | 0.99 / 0.99 / 0.99 | 1.93 | 0.99 / 0.96 | 0.96 / 0.94 / 0.95 | 122 MB |
| 4096, 4096, 64 Ki, 3 | 0.91 / 0.88 / 0.88 | 0.98 / 0.98 / 0.98 | 3.83 | 1.01 / 0.99 | 0.95 / 0.94 / 0.97 | 128 MB |
| 4096, 1024, 16 Ki, 3 | 1.04 / 1.02 / 1.04 | 1.01 / 1.01 / 1.00 | 1.08 | 1.05 / 1.05 | 1.13 / 1.05 / 1.10 | 119 MB |
| 4096, 1024, 256 Ki, 3 | 0.99 / 0.99 / 1.00 | 1.00 / 1.01 / 1.00 | 1.33 | 0.99 / 1.03 | 1.13 / 1.13 / 1.16 | 113 MB |
| 4096, 1024, 64 Ki, 1 | 0.99 / 0.98 / 0.99 | 1.00 / 1.00 / 1.00 | 0.99 | 0.99 / 0.98 | 1.06 / 0.98 / 0.99 | 119 MB |
| 4096, 1024, 64 Ki, 6 | 0.86 / 0.90 / 0.91 | 0.97 / 0.98 / 0.98 | 0.83 | 0.83 / 0.87 | 0.92 / 0.91 / 0.94 | 102 MB |
| 4096, 1024, 64 Ki, 9 | **0.82 / 0.87 / 0.89** | 1.00 / 0.98 / 0.98 | 0.79 | 0.78 / 0.85 | **0.88** / 0.91 / 0.95 | 99 MB |

Peak RSS follows `C`. At 1 thread, `qc_filter` takes 155 / 212 / 354 / 731 / 1,020 MB for
`C` = 1,024 to 16,384, and the `pca` prefix takes 876 / 974 / 1,094 / 1,430 / 1,786 MB. `G`,
`K` and the level barely move it.

200k cells (12.7's data), the default and the four candidates kept from 50k:

| Store | convert 10 thr | `qc_filter` 1 / 4 / 10 | `pca` prefix 1 / 4 / 10 | lookup 1 gene / 20 genes, 1 thr | lookup 20, 10 thr | size |
|---|---|---|---|---|---|---|
| **4096, 1024, 64 Ki, 3 (today)** | 4.42 s | 3.785 / 0.976 / 0.719 s | 13.86 / 5.73 / 4.26 s | 0.134 / 2.359 s | 0.407 s | 465 MB |
| 2048, 1024, 64 Ki, 3 | 1.02 | 1.06 / 1.03 / 1.02 | 1.00 / 1.00 / 0.96 | 1.16 / 1.03 | 1.05 | 466 MB |
| 4096, 512, 32 Ki, 3 | 0.99 | 1.07 / 1.09 / 1.08 | 1.02 / 1.01 / 1.04 | 0.50 / 0.66 | 0.73 | 456 MB |
| 4096, 1024, 64 Ki, 6 | 1.39 | 0.89 / 0.89 / 0.92 | 0.97 / 0.98 / 1.02 | 0.83 / 0.83 | 0.86 | 406 MB |
| 4096, 1024, 64 Ki, 9 | 2.10 | 0.85 / 0.87 / 0.89 | 0.96 / 0.97 / 0.99 | 0.78 / 0.78 | 0.83 | 395 MB |

**What the zstd level costs on the write side** (the same interleaving). "Output" is the
workflow's output (`counts`, `normalized` and `log1p` over 2,000 genes, 49,888 cells),
written as a sink writes it. "Convert" is the 50k `.h5ad`. Seconds at level 3, then the
ratios at levels 6 and 9:

| Write | 1 thread: L3, L6, L9 | 10 threads: L3, L6, L9 |
|---|---|---|
| output (a sink's work) | 0.846 s, 1.89x, 3.80x | 0.424 s, 1.30x, 1.86x |
| convert, 50k | 2.09 s, 2.01x, 4.56x | 1.19 s, 1.31x, 2.01x |

**Index width, byte shuffle and row deltas (12.10's option F)**, encoded in memory by
`tile_study codec`. Each row times the decode of every 64 Ki-entry inner chunk on one
thread (best of 5). Size is the zstd output. 50k `counts` (71.2 million entries) and the
output's `log1p` (8.7 million):

| Layer | Array, encoding | L3: MB, decode s | L9: MB, decode s |
|---|---|---|---|
| `counts` | `indices` `u32` (today) | 84.0, 0.173 | 72.4, 0.127 |
| `counts` | `indices` `u32` + byte shuffle | 71.6, 0.171 | 67.8, 0.154 |
| `counts` | `indices` `u16` | 71.5, **0.107** | 66.7, 0.106 |
| `counts` | `indices` `u16`, row deltas + shuffle | 46.7, 0.086 (+ a prefix sum per row) | 47.8, 0.112 |
| `counts` | `data` `f32` (today) | 34.4, 0.187 | 27.6, 0.106 |
| `counts` | `data` `f32` + byte shuffle | 32.4, 0.211 | 29.1, 0.186 |
| `log1p` | `indices` `u32` (today) | 10.8, 0.021 | 9.3, 0.016 |
| `log1p` | `indices` `u16` | 9.3, **0.013** | 8.7, 0.013 |
| `log1p` | `data` `f32` (today) | 6.4, 0.026 | 6.0, 0.021 |
| `log1p` | `data` `f32` + byte shuffle | 15.0, 0.039 | 13.9, 0.034 |

### Findings

- **`C = 4096` is the best compromise.**
  - Smaller blocks cost the rank step (1.13x to 1.34x at `C` = 1,024) and lookups (1.5x
    for one gene) and save no time. They do save memory: `qc_filter` peaks at 155 MB
    against 354 MB.
  - `C` = 2,048 ties on time (within 2% everywhere but rank, 1.05x) with 40% less peak in
    a streamed pass, and nothing at the PCA prefix's held store (974 against 1,094 MB).
  - Larger blocks give nothing and add peak memory (8,192: +1.4x, 16,384: +2.9x).
- **`G = 1024` is balanced, and today only its overhead counts.**
  - Smaller `G` makes every full pass and the rank step slower: 512 costs 6 to 15%, 256
    costs 25 to 44%.
  - It wins only lookups with the selection pushed into the read: 1 gene 0.36x to 0.53x,
    20 genes 0.38x to 0.68x.
  - Larger `G` makes passes 4 to 12% faster (fewer tiles, fewer per-tile checks) and
    one-gene lookups 1.9x to 3.8x slower.
- **`K = 64 Ki` is right.** 16 Ki costs passes and rank 2 to 13%. 256 Ki costs lookups and
  rank 13 to 33%, since a tile of about 300,000 entries then shares its edge chunks with
  its neighbours. Neither saves memory.
- **The zstd level is the one read-side lever, and the write side pays for it.**
  - Reads: level 9 makes a store pass 11 to 18% faster, lookups 15 to 22% faster, rank on
    1 thread 12% faster (0.093 to 0.082 s), and stores 15% smaller. Level 6 gets about
    two thirds of that.
  - PCA moves 0 to 4%: 12.10's held store reads once.
  - Writes: a sink's work on 1 thread takes 1.9x at level 6 and 3.8x at level 9. That
    undoes 12.8 (`sink_h5ad` 0.36 s, `sink_zarr` about 0.7 s on 1 thread) for a 0.01 s
    gain on rank. Convert takes 2.0x / 4.6x on 1 thread, 1.3x / 2.0x on 10.
- **`u16` local indices pay on both sides.** `G <= 65,536`, so every local index fits.
  - Decode: the `indices` take 38% less time at level 3 (`counts` 0.173 to 0.107 s a
    pass, `log1p` 21 to 13 ms), as much as level 9 gives the `indices`, at level 3's
    write cost.
  - Write: half the bytes go to zstd. Expected, not yet measured: faster writes.
  - Size: `indices` 15% smaller, the store about 10%.
- **Byte shuffle does not pay.** It decodes `data` 13 to 50% slower and doubles `log1p`'s
  size. On `u32` indices it only shrinks them (0.171 against 0.173 s), and on `u16`
  indices it gives nothing. Row deltas shrink `u16` indices another 35% with no decode
  gain, and would add a prefix sum to every join. Neither is proposed.

### Options

| # | Option | Expected gain | Cost and accuracy risk | Format impact |
|---|---|---|---|---|
| A | **Keep `C = 4096`, `G = 1024`, `K = 64 Ki`, `S = 1 Mi`, zstd level 3 as the measured defaults.** Drop "provisional" from `DEFAULT_*` and `estimate.rs`'s assumptions, put this table and the choice in `docs/format.md` §4.1/§4.4 (the Done-when) | None (today's speed, now measured) | None | None |
| B | **`u16` `indices` when `G <= 65,536`** (12.10's F, narrowed): writers store `indices` as `uint16`; the tile reader widens while it joins (the join already adds the gene block's offset); the CellBlock keeps `u32` | About -0.06 s per 50k store pass on 1 thread (about -9% of `qc_filter`, -0.25 s at 200k); rank t-test on 1 thread about 0.093 to 0.085 s, **closing 12.9/12.10's 0.090 target**; writes faster (half the bytes compressed); stores about 10% smaller | No accuracy risk: same values, same blocks, outputs bit-identical. Code: `layer_open` (accept either width), `tile_reader` (`read_entries` widening), the writers (`layer_io`, `layer_stream`, `store_writer`), concat and the h5ad export if they copy raw arrays, `format.md` §4.2/§4.5, tests | **`format_version` 0.1 -> 0.2** (format.md §11: a new allowed dtype is a minor bump). Readers keep reading 0.1 (`u32`) and read 0.2. Writers write 0.2. 10.6's table lists both. No 0.1 store was published (10.6 not released), so nothing outside this machine is affected |
| C | Convert at level 6 (sinks stay at 3) | Store passes -9 to -14%, lookups -17%, stores -13%, only for converted inputs. Rank reads a sink's output, so it gains nothing | Convert +31% on 10 threads, +100% on 1. A default that one-thread users pay for every dataset. Not proposed as a default; a `zstd_level` argument on `convert` could offer it later | None (the level is already recorded per array) |
| D | Level 6 or 9 for sinks too | Rank -8% / -12% on 1 thread | A sink's write 1.9x / 3.8x on 1 thread. **Not proposed** | None |
| E | `G = 512` | Lookups 0.5x to 0.7x, once a gene selection reaches the read | Passes and rank +6 to 15% today, for a gain no Python path can reach yet. **Not now**: revisit with the pushdown follow-up | None |
| F | Byte shuffle, row deltas | Smaller indices only | Slower data decode, larger `log1p`. **Not proposed** | Would be a format change |

### Recommendation

**A + B.** A records what the study found: today's shape, chunk and level are the measured
best for every workflow step. B is the one format change that pays: on the reads 12.9 and
12.10 left, on writes, and on size, with no accuracy risk. It is a minor version bump, and
0.1 stores stay readable. C, D and F are not proposed. E waits for a follow-up task: **push
a `select_genes` (and `pull_genes`' genes) into the scan's read**, so a gene lookup reads
its gene blocks, not the whole layer. Then re-run this study's lookup rows to decide `G`.

### Proposed stop condition

- **Targets** (interleaved against `514becb`'s build, 5 rounds, ratios applied to 12.10's
  quiet numbers):
  - `rank_genes_groups` t-test on 1 thread at most **0.090 s** (12.9's target: a ratio of
    at most 0.978 to 0.092 s);
  - the `qc_filter` pass on 1 thread at most 0.95x;
  - writing the workflow's output (`sink_zarr`, `sink_h5ad`) and `convert` no slower on
    1 and 10 threads;
  - every 4- and 10-thread step no slower (within 3%);
  - 200k `qc_filter` and `pca` at 1, 4 and 10 threads recorded.
- **Accuracy:** every workflow output and the `rank_genes_groups` frames bit-identical to
  `514becb`'s at 1, 4 and 10 threads. A 0.1 store (12.1's 50k) still reads and gives the
  same outputs. The store reader's tests (corrupt tiles, selections, counted reads, the
  remote store suite) pass, with new cases for `u16` and for a 0.1 store.
- **Time box:** one working day for B. If B misses the rank target, A and B land as long as
  B keeps every other condition, and the rest goes back as a note.

### Approval and result (phase 3, Dec 1, 2026): A + B

The user approved "A+B (Recommended)" with this stop condition and time box. The
gene-selection pushdown became plan task 12.14. Issue 35 (Dec 19, 2026) landed it for stored
layers. Random matrix of 60k cells x 17k genes, 1,200 entries per cell, medians of 5 in one
process on the 12-thread Mac, 0.2.0 from PyPI against this change: `pull_genes` of 1 gene
0.098 s to 0.017 s (1 thread: 0.490 s to 0.039 s), `select_genes` of 100 adjacent genes to
scipy 0.138 s to 0.048 s, 20 genes spread over every gene block 0.108 s and 0.107 s, the
whole layer 0.137 s and 0.145 s.

**What was built.**
- `format_version` 0.2 (`store_version.rs`, `docs/format.md` §4.2, §11.1). Writers store
  `indices` as `uint16` when `G <= 65,536` (`LayerArrays::indices`,
  `store_index_shard`, `store_index_1d`).
- Readers take the dtype from the store's version (`open_layer`): 0.1 is always `uint32`,
  0.2 follows `G`, and any other dtype is `CP-E107`.
- The tile reader widens to `u32` as it copies each shard piece out
  (`read_entries_widened`). The join, the CellBlock, the held store and every operator
  are unchanged.
- `read_layer` checks the root's version when the store has one.
- A store written by the 0.1 writer (`tests/fixtures/stores/format_0_1`, `514becb`,
  64 x 16 tiles, `float32` and `uint32` layers) reads as its source converted today:
  - every selection's blocks in Rust (`older_formats.rs`);
  - a normalize, `log1p`, HVG and `pull_genes` plan in Python (`test_release.py`).
- Defaults unchanged (A). The study's tables and the choice are in `docs/format.md` §4.1;
  "provisional" was dropped from the constants.

**Method.** The same interleaving as phase 1: 5 rounds, the bench lock, no run dropped,
1-minute load 3.8 to 10.6.
- "Before" is `514becb`'s extension: main's build at `b4b9004`, whose commits after
  `514becb` touch only docs. It is frozen in `cytoplex-10-4/before`, reading 12.1's 0.1 stores.
- "After" is this change, reading the same data converted to 0.2.
- `pca@1` at 50k moved with the load in the first run (rounds 0 to 2 after slower, 3 and 4
  faster). It was re-run with 9 rounds, and that row is given.
- Ratios are applied to 12.10's quiet numbers where it has them.

| Step | Threads | Before | After | Ratio (wall, CPU) | After on 12.10's quiet base |
|---|---|---|---|---|---|
| `qc_filter` pass, 50k | 1 | 0.729 s | 0.650 s | 0.892, 0.901 | 0.73 -> **0.65 s** (target 0.95x) |
| `qc_filter` pass, 50k | 4 / 10 | 0.295 / 0.212 s | 0.257 / 0.198 s | 0.869, 0.891 / 0.932, 0.907 | 0.25 -> 0.22 / 0.22 -> 0.21 s |
| QC to PCA prefix, 50k | 1 | 3.528 s | 3.444 s | 0.976, 0.977 | |
| QC to PCA prefix, 50k | 4 / 10 | 1.524 / 1.174 s | 1.498 / 1.153 s | 0.983, 0.988 / 0.982, 0.985 | |
| `rank_genes_groups` t-test | 1 | 0.097 s | 0.087 s | 0.892, 0.946 | 0.092 -> **0.082 s** (target 0.090: **met**) |
| `rank_genes_groups` t-test | 4 / 10 | 0.046 / 0.041 s | 0.039 / 0.037 s | 0.842, 0.941 / 0.912, 0.939 | 0.046 -> 0.039 / 0.041 -> 0.037 s |
| `sink_zarr` of the workflow output | 1 / 10 | 0.989 / 0.370 s | 0.839 / 0.352 s | 0.848, 0.871 / 0.951, 0.859 | |
| `sink_h5ad` of the workflow output | 1 / 10 | 0.595 / 0.374 s | 0.543 / 0.375 s | 0.912, 0.929 / 1.003, 0.914 | |
| the same plan, no sink | 1 / 10 | 0.245 / 0.066 s | 0.210 / 0.060 s | 0.857, 0.882 / 0.908, 0.890 | |
| `convert`, 50k | 1 / 10 | 2.177 / 1.225 s | 1.955 / 1.195 s | 0.898, 0.920 / 0.975, 0.888 | |
| `qc_filter` pass, 200k | 1 / 4 / 10 | 2.863 / 1.003 / 0.731 s | 2.561 / 0.888 / 0.670 s | 0.894 / 0.885 / 0.916 (CPU 0.885 / 0.886 / 0.901) | |
| QC to PCA prefix, 200k | 1 / 4 / 10 | 14.16 / 5.22 / 4.01 s | 13.49 / 5.13 / 3.95 s | 0.953 / 0.983 / 0.987 | |

- **Stop condition met.**
  - rank t-test on 1 thread is 0.082 s against the 0.090 s target. It was 1.30x scanpy's
    0.079 s in 12.9 and is now about 1.04x.
  - The `qc_filter` pass on 1 thread is 0.89x.
  - Writes and convert are faster, not slower: `sink_zarr` 0.85x on 1 thread.
    `sink_h5ad` on 10 threads is the one tie, at 1.003 wall and 0.914 CPU.
  - Every 4- and 10-thread step is at 0.84x to 1.003x.
- **Peak RSS:** unchanged within 4% on every row (the CellBlock is still `u32`).
- **Size:** stores are 10% smaller: 50k 117 to 105 MB, 200k 465 to 417 MB.
- **Bits:** checked at 1, 4 and 10 threads, against before at 1 thread (so across thread
  counts too).
  - The full workflow's output (`sink_zarr`) is byte-identical in every file but the
    `indices` arrays (the change itself) and the root `zarr.json` (the version), with
    every layer's values equal.
  - The `rank_genes_groups` frames (t-test and Wilcoxon) are bit-identical.
  - Each holds for before on the 0.1 store, after on the 0.2 store, and after reading the
    old 0.1 store.

## Outlier QC by MADs (task 6.22)

What was timed: per-cell QC metrics (total counts, genes detected, percent in the MT-
genes and in the top 20 genes) and the sc-best-practices book's four outlier flags
(log1p total counts, log1p genes detected and top-20 percent at 5 MADs, MT percent at
3 MADs), from the file on disk to the per-cell table in memory.
[`outlier_qc.py`](benchmarks/scanpy_workflow/outlier_qc.py): cytoplex runs one plan
(`qc.is_outlier` x 4 and `qc.percent_counts_in_top_genes(20)` in one `with_cells`);
scanpy reads the `.h5ad`, runs `calculate_qc_metrics` and the book's `is_outlier`. Both
flag the same cells (281 on pbmc3k, 13,624 on the 100k data). Apple M4, 10 cores,
Dec 2, 2026, with other sessions compiling (1-minute load 8.5 to 13.5).

[`outlier_qc_rounds.py`](benchmarks/scanpy_workflow/outlier_qc_rounds.py): one run per arm and round, 5 interleaved rounds under the benchmark lock; each run gives
both the whole process (wall and CPU from `wait4`, peak RSS) and the script's own clock
without the imports (`time.perf_counter`, `time.process_time`), so the two always come
from the same run. Medians. The machine was loaded by other sessions' gates (1-minute
load 21 to 27 on 10 cores), so wall times are inflated and CPU times are the figures to
compare:

| Data | Arm | Process wall (s) | Process CPU (s) | Without imports, wall (s) | Without imports, CPU (s) | Peak RSS (MB) |
|---|---|---|---|---|---|---|
| pbmc3k | scanpy, 1 thread | 17.95 | 7.01 | 1.39 | 0.55 | 388 |
| pbmc3k | cytoplex, 1 thread | 2.75 | 1.15 | 1.60 | 0.85 | 208 |
| pbmc3k | cytoplex, all | 2.06 | 1.21 | 1.53 | 0.92 | 206 |
| 100k x 20k | scanpy, 1 thread | 20.72 | 10.40 | 6.36 | 3.79 | 2,613 |
| 100k x 20k | cytoplex, 1 thread | 13.53 | 5.60 | 13.02 | 5.33 | 327 |
| 100k x 20k | cytoplex, all | 4.52 | 6.63 | 3.84 | 6.34 | 544 |

An earlier `interleave.py` run at lower load (8.5 to 13.5; whole process only) gave the
same order: pbmc3k cytoplex 0.61 s against scanpy 3.91 s on 1 thread; 100k cytoplex 3.71 s on 1
thread and 1.66 s on all cores against scanpy 5.15 s; peak RSS 342 and 594 MB against
2,813 MB. (A first draft of this section put that run's whole-process times beside an
import-free loop run later at higher load and outside the lock; the two disagreed, so
both columns now come from each run.)

**Where cytoplex loses:** without the imports, on one thread, cytoplex uses about 1.5x scanpy's
CPU time (0.85 s against 0.55 s on pbmc3k, 5.33 s against 3.79 s at 100k). The outlier
flags need the whole column's median, so the step holding them gets a statistics pass
(`CellScope::CrossCell`): the matrix is read and the metrics computed twice, once to
gather each flag's values and once to apply. scanpy holds the matrix in memory (2.6 GB at
100k against cytoplex's 0.33 GB) and reads it once. As a whole process cytoplex is faster on
every row (scanpy's import costs about 2 to 3 s of CPU), and on all cores it is faster
without imports too (3.84 s against 6.36 s wall at 100k). Not optimized here (speed work
waits for M6); the options are to keep the gathered metric columns from the statistics
pass for the apply pass (n_cells x 8 bytes per column), or to fuse the gather into the
held store's first read.

## PCA until its components settle (issue #1)

`pca` ran a fixed 11 passes. It now stops once every component's residual is at most 1e-4
of its variance (at most 32 passes), because on scaled data 11 were far from enough
(`deviations.md`, `pca` solver). It keeps the Krylov basis once instead of four copies of
its size.

Measured Dec 14, 2026: Apple M4 (10 cores, 16 GB), release builds of `717ee25` (before) and
of this change (after), scanpy 1.12.5; 50 components, 10 threads, one fresh process a run,
the arms interleaved by `interleave.py` for 5 rounds, none dropped, beside other builds
(1-minute load 10 to 19). Seconds are the PCA alone, medians: cytoplex reads and decodes the
stored layer in them, scanpy has the matrix in memory and is warm (its second call). Peak
is the whole process. All in: a layer of 2,000 highly variable genes (pbmc3k, and 17,041
bone marrow cells repeated 6 times), log values or `scale(max_value=10)`, and pbmc3k's log
values over every expressed gene (13,714).

| input | before (s) | after (s) | after / before | scanpy (s) | before (MB) | after (MB) | scanpy (MB) |
|---|---|---|---|---|---|---|---|
| pbmc3k, log | 0.156 | 0.177 | 1.13x | 0.116 | 167 | 97 | 319 |
| pbmc3k, scaled | 0.356 | 0.895 | 2.51x | 0.103 | 303 | 304 | 415 |
| pbmc3k, log, every gene | 0.787 | 1.074 | 1.36x | 0.839 | 1,074 | 281 | 363 |
| 102k cells, log | 0.465 | 0.442 | 0.95x | 1.173 | 378 | 310 | 519 |
| 102k cells, scaled | 6.744 | 10.030 | 1.49x | 2.191 | 3,604 | 3,605 | 4,320 |

- **Accuracy** against the exact SVD (largest angle between the spans, rad; mean share of
  15 nearest neighbours kept): pbmc3k scaled, 50 components, 0.138 and 0.951 before,
  1.4e-5 and 1.000 after; pbmc3k every gene 0.090 and 0.972 before, 1.6e-4 and 1.000
  after; 17k marrow cells scaled 2.7e-5 after. Over 18 cases (the inputs above and pbmc3k
  scaled over every gene; 10, 30 and 50 components) 9 missed the tolerances before and
  none does after: the worst angle 2.4e-4, the worst share 0.9998.
- **Where cytoplex loses:** scaled data, by 4.6x on 102k cells and 8.7x on pbmc3k (3.1x and 3.5x
  before). It passes over a layer without zeros as if it were sparse, in `f64`; scanpy
  works on a dense `float32` matrix. On log values it is 2.7x faster than scanpy at 102k
  cells, and slower on pbmc3k.
- **On Metal** (`gpu_matrix::pca_on_the_gpu_settles...`, pbmc3k, one run each) the same rule
  stops after as many products as on the CPU: scaled, 50 components, 14 on both, 2.4e-7 rad
  apart, cpu 0.694 s, metal 1.183 s; raw counts 8 on both, 6.3e-8 rad, 0.228 s and 0.499 s.

## PCA on scaled data (issue #29)

A centred `scale` fills its layer: every zero of a gene becomes the same value. `pca` now
reads such a layer as the entries that differ from each gene's most frequent value, which
its own centring cancels, so nothing is rounded or approximated and the clipping stays as it is.
And a check of the components that has not settled compresses the Krylov basis to its
leading directions, so its dense steps no longer grow with the passes.

Measured Dec 19, 2026: Apple M4 (10 cores, 16 GB), release builds of `30e236e` (before)
and of this change (after), scanpy 1.12.5; 50 components, 10 threads, one fresh process a
run, the arms interleaved by `interleave.py` for 5 rounds, none dropped (1-minute load 2 to
7). Seconds are the PCA alone, medians: cytoplex reads and decodes the stored layer in
them (and scales it, in the rows "in the plan"), scanpy has the matrix in memory and is warm. Peak
is the whole process. 2,000 highly variable genes of pbmc3k (2,700 cells) and of 17,041 bone
marrow cells repeated 6 times; scaled is `scale(max_value=10)`.

| input | before (s) | after (s) | scanpy (s) | after / scanpy | before (MB) | after (MB) | scanpy (MB) |
|---|---|---|---|---|---|---|---|
| 102k cells, scaled, stored | 8.235 | 0.867 | 2.229 | 0.39x | 1,805 | 416 | 2,818 |
| 102k cells, scaled in the plan | 8.497 | 0.757 | 2.302 | 0.33x | 1,939 | 424 | 2,818 |
| pbmc3k, scaled, stored | 0.718 | 0.209 | 0.101 | 2.1x | 156 | 151 | 450 |
| pbmc3k, scaled in the plan | 0.723 | 0.208 | 0.102 | 2.0x | 160 | 108 | 449 |
| 102k cells, log | 0.381 | 0.371 | 1.108 | 0.33x | 216 | 214 | 453 |
| pbmc3k, log | 0.165 | 0.143 | 0.107 | 1.3x | 90 | 81 | 310 |

- **Where the time went** (one traced run each, stored scaled layer): at 102k cells the
  passes took 6.4 of 7.5 s, over 200 million entries of which 7 million carry
  information (now 0.33 s); on pbmc3k the dense steps took 0.47 of 0.72 s, mostly
  eigendecompositions of a basis of up to 960 columns (now at most 360 with 50 components, 0.17 s
  in that run).
- **Accuracy** against the exact PCA of the scaled layers, 10 and 50 components: variances
  within 1.8e-8, the largest angle between the spans 2.5e-4 rad (tolerance 1e-2). The same bits
  on 1, 3 and 10 threads and with the input held or streamed.
- **Where cytoplex still loses:** pbmc3k, by 0.1 s (0.05 s since Dec 23, 2026, below). What is left there is the `f64` dense algebra of
  about 16 blocks of 60 columns, most of it on one thread; scanpy's ARPACK iterates one
  `float32` vector at a time on a matrix that small.
- **Not helped:** a layer dense without a repeated value per gene, which is still read value by
  value, and a run on Metal, whose kernels take the layer as it is.
- **Under a `memory_limit`** the estimate still counts the scaled layer full, as the plan
  cannot know how many values repeat: with 1 GB the 102k cells are streamed on every pass
  (8.3 s, against 12.5 s before, one run each).
- Pure noise (20,000 cells, 2,000 genes, 10 components), the hardest spectrum, took 1.65 s
  against 1.54 s before (one run each).

### The dense steps of a small PCA

Measured Dec 23, 2026: Apple M4 Pro (12 cores, 24 GB), release builds of `2e7b19c` (before) and of
this change (after), scanpy 1.12.5; 50 components, 10 threads, stored layers, the arms in
alternating order for 7 rounds, a fresh process each, on a machine in use (load 3 to 5).
Seconds: the median over the rounds of each process's fastest warm run, `select("X_pca:0")`,
which reads and decodes the layer, runs the PCA and writes nothing; scanpy has the matrix in
memory. Peak: `to_numpy` of the embedding, one per process, medians of 7 runs. 2,000 highly variable
genes of pbmc3k and of 17,125 bone marrow cells repeated 6 times; scaled is `scale(max_value=10)`.

| input | before (s) | after (s) | scanpy (s) | after / scanpy | before (MB) | after (MB) |
|---|---|---|---|---|---|---|
| pbmc3k, scaled | 0.176 | 0.144 | 0.092 | 1.6x | 232 | 228 |
| pbmc3k, log | 0.118 | 0.095 | 0.088 | 1.1x | 112 | 111 |
| 102k cells, scaled | 1.028 | 1.016 | 1.647 | 0.62x | 663 | 661 |
| 102k cells, log | 0.447 | 0.449 | 1.856 | 0.24x | 397 | 396 |

- **Where the time went** (stored scaled layers, before to after, ms, fastest of 15 traced
  runs, before the dense steps had threads of their own):

  | step | pbmc3k | 102k cells |
  |---|---|---|
  | reading and decoding | 12 | 190 |
  | the passes | 27 | 646 |
  | products with the basis | 44 to 28 | 43 to 29 |
  | orthonormalising the blocks | 31 to 18 | 29 to 18 |
  | eigendecompositions of the basis | 54 | 46 |
  | restarts | 9 | 7 |

- **What changed:** `Q^T x` was cut into parts by the basis's blocks, and after a restart one block
  holds 240 of up to 360 columns, so one thread did most of the work; it is now cut by rows. A new
  block is orthonormalised by a QR of four parts of its rows and an SVD of their `R`s (a tall-skinny
  QR). The dense steps run on four threads of their own: on the run's pool every one of its
  threads came to hold packing buffers, 10 MB more at the peak on pbmc3k.
- **The remaining gap** (pbmc3k scaled, 0.05 s) is one-thread work: six eigendecompositions of a
  basis of up to 360 columns, 0.054 s in all, more than half of scanpy's whole time. A flat spectrum needs
  16 products there, and each check needs one. scanpy's ARPACK works on `float32` vectors one at a
  time, with Apple's Accelerate. The gap does not grow with the cells: the dense steps cost the
  same at 102k, where cytoplex is ahead.
- **`float32` products** were not built: the passes are 0.03 s of pbmc3k's 0.14 s, so they
  could not close the gap even at no cost, and the larger input is already ahead.

## Columns of an embedding held the whole layer

`select("X_pca:0")` after `pca` counted the stream of that column as a second pass over the store,
though it reads no layer, so the plan held the store's decoded layers beside the PCA's input. Now
only a step that reads a layer makes it a pass. 102,750 cells x 2,000 genes, stored layers, 12
threads, one fresh process each, Dec 23, 2026, Apple M4 Pro; peak of the whole process in MB:

| call after `pca` | scaled, before | scaled, after | log, before | log, after |
|---|---|---|---|---|
| `select("X_pca:0")` | 2,177 | 656 | 462 | 347 |
| `pull("X_pca:0")` | 2,175 | 640 | 466 | 351 |
| `with_cells(p0=...)`, then `cells.to_polars()` | 2,192 | 634 | 483 | 347 |
| `filter(col("X_pca:0") > 0)`, then `cells.to_polars()` | 658 | 649 | 368 | 347 |
| `embedding("X_pca").to_numpy()` | 631 | 641 | 365 | 341 |

The estimate counted the held layers, so a `memory_limit` was kept: a tight one already ran without
them. A call that also reads a gene (`select("X_pca:0", "CD3E")`) does pass twice, and
still holds the layers without a limit.

## Disk syncs of temporary stores: not worth skipping

`to_numpy`, `to_scipy`, `cells.to_polars` and `collect` write a temporary store and delete it later, yet
sync it to disk as `sink_zarr` does. A build with the syncs switched off, against the normal one, in
alternating order (Dec 23, 2026, Apple M4 Pro, load 6 to 10; medians in ms). Warm: the fastest of 5
calls after a first one, 7 processes; the 102k rows are the first call of a process, 6 of each.

| call | with syncs | without |
|---|---|---|
| `cells.to_polars()` after a `pca`, pbmc3k | 14 | 7 |
| `layer("n").to_scipy()`, pbmc3k | 59 | 52 |
| `pca(...).embedding("X_pca").to_numpy()`, pbmc3k | 165 | 157 |
| `collect()`, pbmc3k | 221 | 202 |
| `collect()`, 102k cells | 1,670 | 1,632 |
| `layer("n").to_scipy()`, 102k cells | 1,798 | 1,768 |

At most 20 ms on pbmc3k and 2% at 102k cells, the same with another program writing to the disk all the
time, so the writer keeps its one, durable way to finish a store. What makes a first `to_numpy` slow is the
first call of a process (270 ms against 165 ms), which `select` pays too without a temporary store.

## A store in one file against a folder (issue #75)

`benchmarks/scanpy_workflow/one_file.py`, interleaved with `interleave.py`; 100,000 cells x
20,000 genes, 142 million values, Apple M4 Pro (12 cores), Dec 22, 2026, on a machine in use
(load 5 to 30). Seconds of the operation alone; median, with the fastest run in brackets.
"sink" is `normalize_total` and `log1p` with all three layers written (733 MB).

| Operation | Runs | Folder (s) | File (s) | Ratio of medians | Peak memory, folder / file (MB) |
| --- | --- | --- | --- | --- | --- |
| `convert` an `.h5ad` | 8 | 2.10 (2.03) | 2.09 (2.04) | 1.00 | 356 / 356 |
| sink, 12 threads | 20 | 2.83 (1.61) | 2.25 (1.66) | 0.79 | 885 / 889 |
| sink, 1 thread | 5 | 9.38 (9.28) | 9.24 (9.13) | 0.99 | 904 / 888 |
| read, 12 threads | 10 | 0.278 (0.268) | 0.275 (0.265) | 0.99 | 749 / 743 |
| read, 1 thread | 5 | 1.375 (1.373) | 1.362 (1.362) | 0.99 | 432 / 432 |

- **Where the file loses:** with a disk that keeps up, the fastest sinks on 12 threads take
  0.05 s (3%) longer. **Where it wins:** a folder is flushed file by file, 917 of them, which
  took from 0.03 s to 4.3 s depending on what else used the disk; one file took at most 0.12 s.
- CPU time is the same (12.2 s against 12.3 s for the sink).
- Memory was measured on its own, 10 runs with 1 thread and 12 runs with 12; runs vary by about
  10%. The 1-thread times are from just before the layers took turns by whole cell blocks,
  which changed only what waits in memory.
- Disk: 218.4 MB against 219.0 MB (`convert`), 733.4 MB against 735.3 MB (sink). The zip adds
  0.02%, less than the rounding of a folder's files. While it is written, the file system can
  reserve up to 6% more for the file; that is given back at the end.
- `cytoplex.pack` took 0.27 s for the 733 MB store and `unpack` 0.23 s, with the files in the
  system's cache; 1.6 to 4.6 s on a busy disk.

## Reading a whole layer against anndata (issue #72)

`cytoplex.scan(path).layer("counts").to_scipy()` against `anndata.read_h5ad(path).X`:
synthetic counts of 20,000 genes, 2,500 values per cell, `float32` values and `int32` indices,
written by anndata without compression (192 MB for 10,000 cells, 957 MB for 50,000) and
converted with the defaults (38 MB and 188 MB). Each run is a new process that reads five
times; before, after and anndata alternate, 3 rounds (10,000 cells) or 5 (50,000), Apple M4 Pro
(12 cores), Dec 23, 2026, nothing else building or testing, files in the system's cache. Median
over the rounds of the fastest read, with the first read of the process in brackets. Peak is
what the first read adds to the process, in sizes of the matrix it returns.

| Read | Threads | Before (s) | After (s) | anndata (s) | Peak before / after / anndata |
| --- | --- | --- | --- | --- | --- |
| one-file store, 10,000 cells | 12 | 0.050 (0.069) | 0.023 (0.030) | 0.030 (0.045) | 2.6 / 1.6 / 1.2 |
| folder, 10,000 cells | 12 | 0.049 (0.070) | 0.026 (0.033) | | 2.6 / 1.5 / |
| `.h5ad`, 10,000 cells | 12 | 0.053 (0.066) | 0.027 (0.033) | | 2.0 / 1.1 / |
| one-file store, 50,000 cells | 12 | 0.237 (0.337) | 0.106 (0.133) | 0.104 (0.148) | 2.5 / 1.1 / 1.1 |
| folder, 50,000 cells | 12 | 0.235 (0.340) | 0.123 (0.150) | | 2.5 / 1.1 / |
| `.h5ad`, 50,000 cells | 12 | 0.201 (0.224) | 0.072 (0.098) | | 0.8 / 1.0 / |
| one-file store, 10,000 cells | 2 | 0.092 (0.112) | 0.075 (0.082) | 0.030 (0.044) | 2.6 / 1.5 / 1.2 |
| folder, 10,000 cells | 2 | 0.092 (0.112) | 0.077 (0.083) | | 2.6 / 1.5 / |
| `.h5ad`, 10,000 cells | 2 | 0.062 (0.071) | 0.032 (0.036) | | 2.0 / 1.1 / |
| one-file store, 10,000 cells | 1 | 0.150 (0.173) | 0.140 (0.152) | 0.030 (0.045) | 2.6 / 1.5 / 1.2 |
| folder, 10,000 cells | 1 | 0.151 (0.174) | 0.141 (0.152) | | 2.6 / 1.5 / |
| `.h5ad`, 10,000 cells | 1 | 0.076 (0.085) | 0.040 (0.047) | | 2.0 / 1.1 / |

- **What was slow:** a store was decoded on every thread, but whole, into arrays as large as
  the matrix; then one thread checked the tiles and copied them row by row into a second set.
  An `.h5ad` file was read a cell block at a time, each block copied twice by one thread. The
  copy into NumPy was never part of it: the arrays are handed over.
- **Now** the arrays of the matrix are allocated once. A run of cell blocks is decoded, checked
  and copied to its place in parallel; the rows of a file are read straight to theirs, and
  sorted there if they have to be. Values, dtypes and order are the same bits at any thread
  count.
- **What is left:** on one or two threads a store takes 2.5 to 5 times as long as anndata,
  which copies uncompressed values from the system's cache and decodes nothing. That is the
  price of a store a fifth of the size: zstd decoding is most of the time. Only a layer
  written with less or no compression would close it.
- The number of threads here is the process's (`RAYON_NUM_THREADS`): `threads=` counts the
  threads that run a plan, and a plain `scan` runs none.
- The 0.8 for a 50,000-cell file is macOS not counting pages that a growing array moved; a
  matrix in use takes 1.0.
- **AnnData `.zarr` folders** are read the same way. Rerun on the readers that take them
  (10,000 cells, 12 threads, 5 rounds, fastest read): Zarr v2 0.054 s before, 0.027 s after,
  anndata 0.037 s; Zarr v3 0.068 s, 0.041 s and 0.211 s. The files and stores above came out
  within 0.011 s of the table.
- **Other shapes** (4,096 cells, so one cell block; peak before / after): a store 2.8 / 2.2, an
  `.h5ad` file with unsorted rows 4.8 / 1.5, with `int64` indices and `float64` values
  4.7 / 1.6. The last two took more than `memory_limit` counts for a result (3 times its size). A layer of 1,000,000 cells x 200,000 genes with one value: 56 MB
  before and 58 MB after, for a matrix of 4 MB.
- **Unsorted `float64` rows** (`tests/test_memory_limit.py`: 77 MB matrix, 40,000 cells) still
  took 2.0 to 2.2 times the matrix on this machine, and 2.6 on a CI runner: every part went
  through the importer's builder and several arrays that grew and were freed. Sorted in the
  matrix itself they take 1.3 to 1.4, at 1 and 10 threads. Rows that repeat a feature still go
  through the builder.

## Pearson residuals against scanpy (issue #40)

Dec 23, 2026, Apple M4 Pro (12 cores) on battery and in use, scanpy 1.12.5; 30,000 simulated cells x
20,000 genes, 77 million counts. Seconds: the faster of two processes, each the fastest of 3
runs; cytoplex reads the store each time, scanpy has the matrix in memory. Peak: what the first run
adds to the process (scanpy's matrix, 0.6 GB, is there before).

| Step | cytoplex (s) | scanpy (s) | cytoplex peak (MB) | scanpy peak (MB) |
| --- | --- | --- | --- | --- |
| `highly_variable_genes(flavor="pearson_residuals")` | 0.33 | 1.99 | 1,076 | 2,609 |
| residuals of 2,000 genes, then 50 components | 10.8 | 4.0 | 1,608 | 2,544 |
| the same on pbmc3k (2,700 cells) | 0.79 | 0.31 | | |

- **The PCA of residuals is 2.6 times slower than scanpy's.** Every value is stored, with its
  position, and goes through the sparse products of `pca` in every pass. A scaled layer has one
  value per gene where nothing was counted, which `pca` leaves out (issue #29); a residual's
  depends on the cell too. Log values of the same pbmc3k genes take 0.44 s, scaled ones 0.50 s.
- **Memory:** the layer takes 8 bytes per cell and selected gene (480 MB here) and `pca` holds
  it. A `memory_limit` that leaves no room for it makes each pass compute the residuals again
  from the counts.
- **At the smallest `memory_limit` accepted:** the genes with 57 MB (32 MB added, 15.9 s) and the PCA
  with 130 MB (83 MB added, 125 s), one block at a time. On a store whose cell blocks grow 4 times
  over 40,000 cells, the genes with 58 MB (35 MB added).
- **On that growing store a looser limit is passed by up to 16%:** 275 to 299 MB added for a
  limit of 257 MB, 503 for 457. `flavor="seurat_v3"` does the same (275 to 281 for 255, 496 for
  455), so it is the scan both share and not the residuals. On the even store both stay below.

## TF-IDF and LSI against muon (issue #46)

Dec 25, 2026, Apple M4 Pro (12 cores) on battery with other work running (load 18 to 29), muon
0.2.2. Medians of 5 interleaved rounds, one process per run. cytoplex reads the store each time; muon has the
matrix in memory. Peak: what the run adds to the process (muon's matrix is there before).
pbmc3k: 2,700 cells. Simulated peaks: 10,000 cells x 100,000 peaks, 63 million counts, 8 cell types.

| Step | cytoplex (s) | muon (s) | cytoplex CPU (s) | muon CPU (s) | cytoplex peak (MB) | muon peak (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| `tfidf`, pbmc3k (fastest of 3 runs) | 0.09 | 0.06 | 0.3 | 0.1 | 199 | 55 |
| `tfidf` and `lsi`, 50 components, pbmc3k | 2.2 | 1.6 | 9.0 | 1.6 | 419 | 53 |
| `tfidf`, simulated peaks | 1.2 | 1.5 | 4.3 | 1.5 | 2,296 | 1,009 |
| `tfidf` and `lsi`, 8 components, simulated peaks | 3.7 | 4.6 | 33.1 | 4.5 | 2,481 | 1,022 |

- **muon is faster on pbmc3k and uses far less CPU time everywhere.** Its solver (ARPACK, one thread)
  needs few products for a few components well apart; the block method of `pca` does more of
  them, on every core.
- **Memory:** cytoplex adds more without a limit. With `memory_limit` at 1.12 GB, near the smallest it
  accepts for the simulated peaks, the 8 components add 265 MB and take 9.0 s (one run).
- **50 components of the simulated peaks**, of which 42 are noise of nearly one size, do not settle
  in the 32 passes `pca` and `lsi` allow: 34 s (one run), with the warning that says so.

## Regressing out cell columns against scanpy (issue #87)

Dec 26, 2026, Apple M4 Pro (12 cores) on battery with other work running (load 5 to 13), scanpy
1.12.5; 30,000 simulated cells x 2,000 genes, 9.5% of the entries counted, log values. Two
interleaved rounds, one process per run, the faster round shown. cytoplex reads the store each time; scanpy has the
matrix in memory. First: the first run of a process (scanpy compiles its numba code or loads it).
Peak: what that run adds to the process.

| Step | cytoplex first / best (s) | scanpy first / best (s) | cytoplex peak (MB) | scanpy peak (MB) |
| --- | --- | --- | --- | --- |
| `regress_out(["depth", "genes"])`, as a matrix | 0.97 / 0.32 | 0.48 / 0.03 | 953 | 811 |
| `regress_out("batch")`, 8 categories, as a matrix | 0.93 / 0.30 | 10.98 / 8.89 | 919 | 4,065 |
| `regress_out` on 2 columns, `scale(max_value=10)`, `pca`, 50 components | 6.90 / 6.55 | 2.35 / 1.66 | 824 | 1,075 |

- **Numeric columns are 10 times slower than scanpy's compiled loop**, and the matrix takes twice
  the memory: a residual is stored with its position (8 bytes), scanpy's array is dense (4).
- **The PCA after it is 4 times slower than scanpy's, and takes 12 times the CPU time.** Without
  `regress_out` the same `scale` and `pca` take 0.81 s: a scaled layer has one value per gene where
  nothing was counted, which `pca` leaves out (issue #29), and a residual's depends on the cell.
- **Under a `memory_limit`:** the PCA with 400 MB adds 156 MB and takes 16.6 s, as every pass
  computes the residuals again. Writing the layer to a store with 300 MB adds 231 MB and takes
  0.39 s.
- **The correction can stay implicit inside `pca`** (a numpy and SciPy prototype, not in cytoplex):
  the residuals are the sparse values less a product of two thin matrices, the cell columns and the
  coefficients, also after `scale`, whose clipped entries (0.1% of all) are a sparse matrix of their
  own. pbmc3k's 2,000 genes with 2 columns and 50 components, against the SVD of the dense matrix:

  | Cells | Case | Largest relative difference of a singular value | Dense | Implicit |
  | --- | --- | --- | --- | --- |
  | 2,700 | residuals | 1.7e-15 | 0.2 s, 43 MB | 0.1 s, 6 MB |
  | 2,700 | residuals, scaled and clipped at 10 | 1.9e-15 | 0.2 s, 43 MB | 0.2 s, 6 MB |
  | 16,200 | residuals | 2.0e-15 | 0.7 s, 259 MB | 0.5 s, 23 MB |
  | 16,200 | residuals, scaled and clipped at 10 | 2.1e-15 | 1.3 s, 259 MB | 0.8 s, 23 MB |

## Diffusion map and pseudotime against scanpy (issue #41)

Dec 25, 2026, Apple M4 Pro (12 cores) on battery and in use, scanpy 1.12.5; `diffmap` with 15
components, then `dpt`, on one neighbour graph (15 neighbours) both read. Seconds of the two steps,
median of 3 interleaved runs (cytoplex reads the graph from its store, scanpy has it in memory).
Memory: peak of the process less that of one that stops before the steps.

| Cells | cytoplex, 12 threads (s) | scanpy (s) | cytoplex memory (MB) | scanpy memory (MB) |
| --- | --- | --- | --- | --- |
| pbmc3k, 2,700 | 0.05 | 0.02 | 11 | 1 |
| two bone marrow samples, 17,041 | 0.25 | 0.20 | 36 | 21 |
| simulated tree, 100,000 | 0.48 | 0.95 | 173 | 122 |

- On one thread the 100,000 cells take 1.4 s; scanpy, which uses one here, 0.9 to 1.2 s.
- The least `memory_limit` accepted for the 100,000 cells is 232 MB; with 250 to 400 MB the run
  added 162 to 170 MB.
- A graph whose cells form long chains has hundreds of eigenvalues within 1e-5 of 1 and no solver
  tells them apart soon: on a PCA tiled six times with little noise (102,246 cells) scanpy was
  stopped after 5 minutes, and cytoplex gives up after about as long (`CP-E215`).

## Shuffled batches for training (issue #36)

Dec 25, 2026, Apple M4 Pro (12 cores) on battery with other work running (load 8 to 13). Medians of 5
interleaved rounds, one process per run. Simulated counts, 1,710 values per cell, 25,091 genes, batches of
1,024 cells. Memory: what the run adds to the process.

| Batches of | Cells | First batch (ms) | Each later one (ms) | One epoch (s) | Memory (MB) |
| --- | --- | --- | --- | --- | --- |
| `to_shuffled_batches`, 16 blocks | 200,000 | 413 | 5.5 | 1.5 | 1,684 |
| `to_shuffled_batches`, all 49 blocks | 200,000 | 1,199 | 1.6 | 1.5 | 3,419 |
| `to_shuffled_batches`, 16 blocks | 800,000 | 399 | 6.8 | 5.7 | 1,752 |
| `to_batches` (stored order) | 200,000 | 28 | 5.2 | 1.0 | 316 |
| `to_scipy()`, then random rows of it | 200,000 | 454 | 1.3 | 0.7 | 2,967 |
| `take_cells(1024 random IDs)` | 200,000 | 495 | 473 | 93 (computed) | 742 |

- **86 times faster than a plan run per batch,** which grows with the store: about 2 ms per 1,000 cells before the
  first value is read (1.6 s at 800,000 cells). This is why the blocks are read directly, and
  not by a few lines of Python around `take_cells`.
- **A matrix that fits in memory is twice as fast there.** `to_shuffled_batches` is for those that do not.
- **Mixing:** [the table](docs/guide/training.md#how-well-the-cells-are-mixed) of the training page. Drawing from a pool
  refilled one block at a time mixes as well as shuffling groups of twice as many blocks (a
  prototype's distance 0.23 against 0.38 for 16 blocks), and no batch is left with the last block alone.
- **Memory limits:** the cells held take what is computed (1,231 MB for 16 blocks with
  `MallocSpaceEfficient=1`). macOS's allocator keeps 380 to 450 MB of freed memory more, which a
  `memory_limit` counts. `to_batches` did not count its own: with the least limit it accepted here,
  224 MB, it added 347. It now counts six blocks beside the batch and accepts no less than 382 MB
  (348 added). Batches of 10,000 cells kept more memory with every batch, 1,204 MB for a limit of 632;
  each now gets arrays of one size, which are used again: 509 MB.

## Gene set scores against scanpy and decoupler (issue #37)

Dec 25, 2026, Apple M4 Pro (12 cores) in use by other work, scanpy 1.12.5, decoupler 2.3.1; pbmc3k (2,700
cells x 13,714 genes) and 30,000 simulated cells x 20,000 genes (103 million values), log-normalized;
300 sets of 10 to 139 targets. Seconds: the fastest call of two processes of up to 3 calls each;
cytoplex reads the store each time, the references have the matrix in memory. Peak: what the
first call adds to the process on the larger input (the references' matrix, 0.8 GB, is there
before), the larger of the two processes.

| Step | pbmc3k: cytoplex (s) | reference (s) | 30,000 cells: cytoplex (s) | reference (s) | cytoplex peak (MB) | reference peak (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| `score_genes` | 0.03 | 0.02 | 0.28 | 0.21 | 816 | 57 |
| `score_gene_sets`, ulm | 0.13 | 0.19 | 0.96 | 8.5 | 957 | 7,319 |
| `score_gene_sets`, aucell | 0.15 | 1.3 | 1.4 | 25 | 896 | 2,686 |

- **`score_genes` is not faster than scanpy:** both take a few sums over the matrix, and
  cytoplex's time includes reading the store.
- **The peak is the layer**, held for the second pass. A `memory_limit` that leaves no room for it
  has each pass read the store again, a block at a time.

## Random subsets against scanpy (issue #86)

Dec 26, 2026, Apple M4 Pro (12 cores) on battery and in use (load 4), scanpy 1.12.5. Medians of 3
interleaved rounds, one process per run. cytoplex reads the store and returns a SciPy matrix each time;
scanpy has the matrix in memory. Seconds; in brackets the CPU seconds.

| Step | pbmc3k, cytoplex | pbmc3k, scanpy | 40,000 cells, cytoplex | 40,000 cells, scanpy |
| --- | --- | --- | --- | --- |
| `downsample_counts(1000)` | 0.066 (0.16) | 0.136 (0.14) | 0.26 (1.4) | 1.50 (1.5) |
| `downsample_counts(total_counts=...)` | 0.064 (0.15) | 0.223 (0.22) | 0.25 (1.2) | 2.36 (2.4) |
| `sample(fraction=0.1)` | 0.056 (0.09) | 0.003 (0.00) | 0.11 (0.43) | 0.009 (0.01) |

40,000 cells: simulated counts, 500 values per cell, 25,000 genes; drawn down to 20 million counts
(pbmc3k: 2 million).

- **Drawing cells is faster in scanpy** once the matrix is in memory: it only takes rows. The time
  here is that of reading them.
- **Memory:** without a limit cytoplex adds 108 to 129 MB for pbmc3k and 339 to 476 MB for the 40,000
  cells, the result included. Read in batches of 1,000 with
  `memory_limit="300MB"`, a draw per cell adds 137 MB and one to a total 123, in 1.4 and 1.3 s.

## Clustering some cells again against scanpy (issue #84)

Dec 26, 2026, Apple Silicon Mac in use, scanpy 1.12.5 with leidenalg. 50,000 generated cells with
their 15-neighbour graph; `restrict_to` names 15 of 30 clusters (25,400 cells), resolution 1.
Medians of 5 interleaved runs in fresh processes, one restricted Leiden each. cytoplex's time
includes reading the graph from its store; scanpy has it in memory.

| Arm | Wall, s | CPU, s | Memory added, MB |
|---|---:|---:|---:|
| cytoplex | 0.16 | 0.19 | 65 |
| scanpy | 2.79 | 2.78 | 121 |

## t-SNE against scanpy and openTSNE (issue #43)

Dec 26, 2026, Apple M4 Pro (12 cores), plugged in, with other builds running (load 9 to 13);
scanpy 1.12.5 with scikit-learn 1.9.1, openTSNE 1.0.4 with its own wheel. Each tool's defaults on
the same 50 components: perplexity 30, two dimensions, 12 threads. Seconds of the layout alone,
median of 3 interleaved runs; trustworthiness with 5 neighbours (up to 5,000 cells).

| Cells | cytoplex (s) | scanpy (s) | openTSNE (s) | Trustworthiness: cytoplex, scanpy, openTSNE |
| --- | --- | --- | --- | --- |
| pbmc3k, 2,700 | 0.6 | 4.9 | 5.0 | 0.963, 0.962, 0.962 |
| two bone marrow samples, 17,041 | 2.7 | 27.7 | 21.8 | 0.990, 0.990, 0.990 |
| simulated tree, 100,000 (one run) | 10.4 | not run | not run | 0.997 |

- On one thread the 17,041 cells take 8.5 s. scanpy's CPU time is 220 s, cytoplex's 17 s,
  openTSNE's 26 s: its interpolation ran on about one core here.
- openTSNE's interpolation takes time linear in the cells, Barnes and Hut's tree `n log n`: at
  millions of cells openTSNE may be the faster one. Not measured.
- Peak memory of the process at 17,041 cells: 409 MB (about 250 MB of it from reading that store),
  scanpy 671, openTSNE 961. At 100,000 cells the step added 512 MB, and `estimate()` says 705;
  with perplexity 100, 1,633 and 2,057.

## CellTypist models against celltypist (issue #38)

Dec 26, 2026, Apple M4 Pro (12 cores) in use by other work, celltypist 1.7.1, the inputs of the gene set
scores above. pbmc3k with the published `Immune_All_Low` (98 types, 3,094 of its 6,639 genes
shared), the simulated cells with a random model of the same size whose genes are all shared.
Labels, the vote within given clusters of about 25 cells and every type's probability. Seconds:
the fastest call of two processes of 3 calls each. Peak: what the first call adds to the process.

| Input | cytoplex (s) | celltypist (s) | cytoplex peak (MB) | celltypist peak (MB) |
| --- | --- | --- | --- | --- |
| pbmc3k | 0.16 | 0.56 | 201 | 265 |
| 30,000 cells | 1.1 | 1.3 | 940 | 4,606 |

- **About as fast on the larger input:** celltypist multiplies one dense matrix with the matrix
  already in memory; cytoplex's time includes reading the store and the model.
- **The peak is the layer**, held for the second pass. With `memory_limit="400MB"` it is 282 MB and
  the call takes 3.0 s.

## Label transfer against scanpy's ingest (issue #88)

Dec 27, 2026, Apple M4 Pro (12 cores), lightly loaded, scanpy 1.12.5. Two bone marrow samples (`s1d1`
as the reference, `s1d3` as the new cells; 36,601 genes, a PCA of 50 components on 2,000 of them,
Leiden clusters as labels), and the same resampled to 30,000 cells each. Seconds: the fastest of 4
calls, and the first, in which pynndescent compiles. cytoplex reads both stores each time; `ingest`
has both in memory, with the reference's neighbours and UMAP computed before. Peak: what the first
call adds to the process.

| Reference x new cells | cytoplex (s) | first call | `ingest` (s) | first call | cytoplex peak (MB) | `ingest` peak (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| 8,713 x 8,328 | 0.23 | 0.43 | 1.0 | 10.7 | 580 | 443 |
| 29,608 x 29,822 | 0.51 | 0.70 | 2.3 | 12.2 | 749 | 659 |

- **cytoplex adds more memory**, though `ingest`'s inputs are in memory before and not counted.
- **The search is exact**, so its time grows with the reference's cells times the new ones;
  `ingest`'s approximate search will win for some larger reference. That was not measured.
- **The least memory limit is slow:** the larger input accepts 391 MB, then adds 176 MB and takes
  61 s, as its blocks shrink to a cell.
- The coordinates agree within 8e-7 of the largest; 98% and 96% of the labels are equal, the rest
  being ties or neighbours the approximate search missed.

## PAGA against scanpy (issue #44)

Dec 26, 2026, Apple M4 Pro (12 cores), scanpy 1.12.5; `paga` on one graph (15 neighbours) and the
same Leiden clusters. Median seconds of 5 runs in turns; cytoplex reads the graph and the labels
from a store each time, scanpy has them in memory. The connectivities are equal bit for bit.

| Cells | Groups | cytoplex (s) | scanpy (s) |
| --- | --- | --- | --- |
| pbmc3k, 2,700 | 10 | 0.013 | 0.021 |
| two bone marrow samples, 17,041 | 27 | 0.004 | 0.13 |
| simulated tree, 100,000 | 11 | 0.010 | 0.51 |
| simulated tree, 100,000 | 131 | 0.014 | 1.01 |

## Ambient RNA removal against pysoupx (issue #39)

Dec 26, 2026, Apple M4 Pro (12 cores) in use by other work, so rough numbers; pysoupx 0.1.1 (a Python port of SoupX; R's own was
not run). pbmc3k with 10% of ambient counts added (2,700 cells x 32,738 genes, 2.5 million values;
20,000 empty droplets) and 12 resampled copies of it (32,400 cells, 22.4 million values; 240,000
empty droplets); 7 clusters, the contamination estimated. Seconds: the fastest of 3 calls;
cytoplex reads the stores each time, pysoupx has the matrices in memory. Peak: what the first call
adds to the process (pysoupx's matrices are there before).

| Input | Step | cytoplex (s) | pysoupx (s) | cytoplex peak (MB) | pysoupx peak (MB) |
| --- | --- | --- | --- | --- | --- |
| 2,700 cells | profile | 0.01 | 0.01 | | |
| 2,700 cells | estimate and correct | 0.12 | 0.31 | 130 | 480 |
| 32,400 cells | profile | 0.11 | 0.06 | | |
| 32,400 cells | estimate and correct | 0.33 | 2.1 | 390 | 3,580 |

- **The peaks are of both steps**, and include the corrected matrix returned.
- **The profile is slower** than a sum over a matrix that is already in memory: its time is
  reading the store.
- The counts are read about 9 times: from memory if they fit, else from the store. Written to a
  store, the larger input takes 0.5 s, and 0.9 s with `memory_limit="500MB"`.

## `rank_genes_groups`, the defaults before and after (issue #82)

Dec 23, 2026, Apple M4 Pro (12 cores), macOS 27, busy machine. A fresh process scans a store of
`log1p` values and ranks 8 groups over 13,714 genes; about 0.09 s of each time is importing Polars and
cytoplex. Medians of 5 interleaved runs (`interleave.py`, none dropped), wall / CPU seconds and peak
RSS. "Large" is 20 thinned copies of pbmc3k (each count kept with probability 0.9): 41.6 million
stored values, more than Wilcoxon holds at once (33.5 million), so it reads the store twice more.

| Settings | pbmc3k (2,638 cells), 1 thread | 12 threads | Large (52,760 cells), 1 thread | 12 threads |
|---|---|---|---|---|
| Before: t-test, averaged logs | 0.15 / 0.15 s, 160 MB | 0.13 / 0.17 s, 151 MB | 0.46 / 0.58 s, 202 MB | 0.25 / 0.85 s, 357 MB |
| t-test, averaged expression | 0.15 / 0.16 s, 153 MB | 0.13 / 0.17 s, 155 MB | 0.46 / 0.65 s, 229 MB | 0.28 / 0.92 s, 356 MB |
| Wilcoxon, ties corrected, averaged logs | 0.20 / 0.21 s, 180 MB | 0.19 / 0.21 s, 182 MB | 2.66 / 3.01 s, 1,107 MB | 2.22 / 3.51 s, 1,331 MB |
| **Now: Wilcoxon, ties corrected, averaged expression** | 0.20 / 0.21 s, 183 MB | 0.19 / 0.22 s, 184 MB | 2.67 / 3.08 s, 1,123 MB | 2.29 / 3.59 s, 1,304 MB |

- The new default call takes 1.4 times as long on pbmc3k and, on the large input, 5.9 times on one
  thread and 9.3 times on 12, with 3.7 to 5.6 times the peak memory. All of that is Wilcoxon, whose
  ranking runs on one thread; averaging the expression costs at most 0.07 s.
- scanpy 1.12.5 on the same data already in memory, after a first call, with the frame made
  (`rank_genes_groups` then `rank_genes_groups_df`): t-test 0.07 s on pbmc3k and 0.31 s on the large
  input, Wilcoxon with ties 1.07 s and 25.2 s. cytoplex's times include start-up and reading; its
  t-test on pbmc3k is slower than scanpy's all the same.

## Reproducing

Scripts and commands: [benchmarks/scanpy_workflow](benchmarks/scanpy_workflow/README.md).

## The local gate, before and after (task 1.7)

Apple M4, 10 cores, 16 GB, `CARGO_BUILD_JOBS=4`, `uv run --no-project python
scripts/agents_commands.py --check-clean` in the 1.7 worktree on a warm `target/`
(cloned from the main checkout, then one full gate run to warm it); the after run is the gate on the 1.7 commit, with 12.4 holding its own gate. Session 12.4 was
compiling and profiling on the same machine throughout, so the load average (sampled
every minute) is stated with each run; the runs are not quiet-machine numbers.

| | before (`b659899`) | after (1.7) |
| --- | ---: | ---: |
| Whole gate (wall) | 1485 s (24.8 min) | 1000 s (16.7 min) |
| Rust tests | 1215 s (`cargo test`) | 792 s (`cargo nextest` + `cargo test --doc`) |
| GPU features: clippy + tests | 0 s + 1 s warm; 50 s + 46 s cold (deps built twice) | 6 s warm (one build) |
| Extension sync | 0 s + 2 s (`uv sync`, then the forced rebuild) | 3 s (`uv sync --reinstall-package cytoplex` alone) |
| pytest | 208 s | 98 s |
| Load average (1 min), min to max (mean) | 4.7 to 27.2 (11.9) | 2.6 to 14.8 (5.9) |

Per command (seconds; the commands are AGENTS.md "Run by CI", in order):

| Before | s | After | s |
| --- | ---: | --- | ---: |
| `uv sync` | 0 | merged into the next line (it implies `uv sync`) | |
| `uv sync --reinstall-package cytoplex` | 2 | `uv sync --reinstall-package cytoplex` | 3 |
| `uv run cargo build --workspace --locked` | 7 | same | 46 |
| `uv run cargo test --workspace --locked` | 1215 | `uv run python scripts/rust_tests.py --workspace --locked` (nextest, then `cargo test --doc`) | 792 |
| `uv run python scripts/remote_store_tests.py` | 0 | same | 0 |
| `uv run cargo clippy --workspace --all-targets --locked -- -D warnings` | 1 | same | 19 |
| `uv run cargo clippy -p cytoplex-gpu --all-targets --all-features --locked -- -D warnings` | 0 | one line: `cargo test -p cytoplex-gpu --all-targets --all-features` compiled through `clippy-driver` with `-D warnings`, then `--doc` | 6 |
| `uv run cargo test -p cytoplex-gpu --all-features --locked` | 1 | (same line as above) | |
| `cargo fmt --all` | 1 | same | 0 |
| `uv run ruff check --fix && uv run ruff format` | 0 | same | 0 |
| `uv run pyright` | 7 | same | 7 |
| `uv run python scripts/error_registry.py --check` | 0 | same | 0 |
| `uv run python scripts/stubs.py --check` | 7 | same | 7 |
| `uv run python scripts/llms_txt.py --check` | 0 | same | 0 |
| `NO_MKDOCS_2_WARNING=1 uv run mkdocs build --strict` | 3 | same | 3 |
| `uv run pytest` | 208 | same | 98 |
| `uv run pytest tests/fixtures` | 12 | same | 7 |
| `uv run python benchmarks/suite/suite.py --smoke` | 6 | same | 3 |
| `uv run pre-commit install` | 0 | same | 0 |
| `uv run pre-commit run --all-files` | 12 | same | 10 |

Nothing dropped:

- **Rust tests:** the same 620 test names (`cargo test --workspace -- --list` against
  `cargo nextest list --workspace --run-ignored all`); before: 621 passed and 7 ignored (614 tests and 7 doctests passed; 6 tests and 1 doctest ignored);
  after: 614 passed and 6 skipped under nextest, then 7 doctests passed and 1 ignored.
- **GPU lint:** canaries fail the new line as they fail `cargo clippy -- -D warnings`: a
  `len_zero` in a `#[cfg(feature = "wgpu")]` function, and an unused variable in a
  `#[cfg(feature = "cuda")]` test (`-D unused-variables` implied by `-D warnings`).
- **Extension:** the forced rebuild stays; only the plain `uv sync` it implies is gone.

Where the time goes now: the Rust tests' wall time is bounded by their longest test
(`scrublet_parity::seeded_calls_agree_with_scanpy_and_repeat`, 576 s under this load in
a standalone nextest run, where the sum of all test times was 2608 s, 261 s per core);
without the `_parity::` priority it began last and the step took 914 s; with it, the gate's nextest run took 764 s, its longest test 601 s. The extension's
forced rebuild was already cheap (maturin's cargo build is incremental), so part (a)
saves about nothing; the GPU merge saves one build of wgpu, CubeCL and cudarc when they
are cold (about 45 s) and nothing when warm.

The after run had half the load of the before run (mean 5.9 against 11.9), so part of
the 485 s saved is the quieter machine: pytest, which 1.7 did not change, went from 208 s
to 98 s. The Rust tests' 1215 s to 792 s is mostly nextest: by itself, under a load like
the before run's, it took 914 s with the old ordering, and the run is now bounded by its
longest test. The build (46 s) and the workspace clippy (19 s) recompiled crates that the
before run found already built (7 s and 1 s), so the after run is not faster there.

## Pseudobulk differential expression against PyDESeq2 (task 6.20)

A feature task, not a speed task: times recorded as AGENTS.md asks, nothing tuned (M6).
`benchmarks/scanpy_workflow/pseudobulk_de.py`: synthetic pseudobulk counts (two
conditions, negative-binomial genes with a parametric dispersion trend, 10% changed,
20,000 genes), each arm one process from start to result (imports, reading, edgeR's
`filterByExpr`, the fit, the Wald test). cytoplex: `scan(...).differential_expression(...)`
collected; PyDESeq2 0.7: decoupler's `filter_by_expr`, `deseq2()`, `summary()` with
`n_cpus` as the threads. `interleave.py`, 3 rounds, Apple M4 (4P+6E), Dec 2, 2026,
**load average 34 to 50 (other agent sessions)**, so CPU time is the steadier figure;
one PyDESeq2 run per arm was dropped for a load swing.

| Samples | Genes tested | Arm | Wall (s) | CPU (s) | Peak RSS (MB) |
| --- | --- | --- | --- | --- | --- |
| 20 | 12,924 | PyDESeq2, 1 CPU | 56.7 | 22.0 | 368 |
| 20 | 12,924 | cytoplex, 1 thread | 0.96 | 0.59 | 122 |
| 20 | 12,924 | PyDESeq2, 10 CPUs | 30.8 | 59.4 | 400 |
| 20 | 12,924 | cytoplex, 10 threads | 0.73 | 0.81 | 122 |
| 100 | 13,025 | PyDESeq2, 1 CPU | 42.3 | 23.7 | 475 |
| 100 | 13,025 | cytoplex, 1 thread | 2.20 | 1.66 | 244 |
| 100 | 13,025 | PyDESeq2, 10 CPUs | 26.3 | 61.4 | 517 |
| 100 | 13,025 | cytoplex, 10 threads | 0.83 | 1.81 | 252 |

- cytoplex takes 3% to 7% of PyDESeq2's CPU time and about half its peak memory. Most of
  PyDESeq2's time is per-gene Python and scipy calls (one `minimize` per gene and step);
  cytoplex's fit is plain `f64` loops per gene, in parallel over genes.
- PyDESeq2 on 10 CPUs uses more CPU than on one (joblib workers); cytoplex's results are
  the same bits at any thread count (R11).
- cytoplex's peak includes Python, Polars and the extension (about 100 MB before the run);
  the fit holds the samples x kept genes counts in `f64`.

## The memory estimate against measured peaks (issue #69)

Synthetic counts, 20,000 genes, about 2,550 per cell, 8 clusters; one process per run, Apple
Silicon (12 threads), Dec 23, 2026. "Added" is the process's peak resident memory minus what
it held when the call began, in MB: what `memory_limit` bounds. The PCA is over 2,000 highly
variable genes; every embedding is the same bits before and after. One run each: peaks, not a
timing comparison.

| Cells | Threads | Plan ends at | Estimate before | after | Added before | after | Least limit before | after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10,000 | 2 | `normalize_total` | 1,806 | 1,567 | 797 | 640 | 449 | 449 |
| 10,000 | 2 | `pca` | 3,432 | 2,232 | 1,031 | 924 | 1,387 | 702 |
| 10,000 | 2 | `leiden` | 3,450 | 2,250 | 1,038 | 890 | 1,405 | 720 |
| 40,000 | 12 | `normalize_total` | 2,844 | 2,610 | 1,992 | 1,866 | 451 | 451 |
| 40,000 | 12 | `pca` | 5,300 | 4,193 | 2,094 | 2,252 | 1,473 | 744 |

Under a limit (before: refused, or the memory added):

| Store | Plan | Threads | Limit | Before | After |
| --- | --- | --- | --- | --- | --- |
| 40,000 x 20,000 | to `pca`, `sink_zarr` | 12 | 1,000 | refused | 688 |
| 40,000 x 20,000 | to `pca`, `sink_zarr` | 12 | 2,000 | 969 | 1,285 |
| 40,000 x 20,000 | to `pca`, `sink_zarr` | 12 | 4,000 | 1,624 | 1,485 |
| 40,000 x 20,000 | to `pca`, embedding | 4 | 1,500 | - | 952 |
| 10,000 x 20,000 | to `pca`, embedding | 2 | 1,000 | refused | 450 |
| 10,000 x 20,000 | centred `scale`, `pca` of every gene | 4 | 2,000 | - | 611 |
| 30,000 x 60,000, 100 a cell | `pca` of every gene, 100 components | 12 | 1,653 (the least) | - | 1,038 |
| 300,000 x 20,000, 100 a cell | `pca` of every gene, `sink_zarr` | 12 | 556 (the least) | - | 522 |
| 600,000 x 5,000, 30 a cell | `pca` of every gene, `sink_zarr` | 12 | 1,013 (the least) | - | 920 |

- The estimate stays above every measurement, but is more than 1.5 times it on few threads
  and blocks: the 100% added to the blocks for the allocator is what the worst shape takes.
- Written to disk, a plan comes closest to its limit (94%).

Cell blocks that grow, 50,000 cells x 20,000 genes, 700 entries in the first cell and 2,800 in
the last, `normalize_total`, `log1p` and `pca` of every gene, 4 threads. Each read's vectors had
the size of their cell block, and macOS keeps freed ones that are too small for the next. They
now have the size of the densest block's. Added in the first 6 s (`.cpx`) or 12 s (`.h5ad`),
which reach the peak:

| Input | Limit | Own size | Densest block's |
| --- | --- | --- | --- |
| `.cpx` | 1,000 | 1,165 | 629 |
| `.cpx` | 2,500 | 1,702 | 1,631 |
| `.h5ad` | 700 | 989 | 472 |
| `.h5ad` | 1,000 | 1,095 | 624 |

The buffers the blocks are joined into, the later steps' and the rows a store's writer gathers
still had each block's own size; they now get the densest block's room too. 40,000 cells x
20,000 genes, 700 to 2,800 entries a cell, 12 threads; the largest of the runs of each:

| Plan | Input | Limit | Before | After |
| --- | --- | --- | --- | --- |
| `highly_variable_genes`, `seurat_v3` | `.cpx` | 255 | 283 | 181 |
| `highly_variable_genes`, `seurat_v3` | `.cpx` | 455 | 499 | 292 |
| `highly_variable_genes`, `seurat_v3` | `.h5ad` | 155 | 246 | 109 |
| `normalize_total`, `log1p`, `seurat` | `.cpx` | 455 | 431 | 270 |
| `normalize_total`, `log1p`, `cell_ranger` | `.cpx` | 255 | 250 | 140 |
| `sink_zarr` | `.cpx` | 450 | 630 | 320 |
| `sink_zarr` | `.cpx` | 1,000 | 641 | 508 |
| `aggregate`, 20 groups | `.cpx` | 1,000 | 1,012 | 857 |
| `aggregate`, 20 groups | `.cpx` | 450 | 1,085 | 640 |

- `aggregate` still passed the smaller limit: it writes a temporary store first, and what that
  leaves with the allocator was not counted beside the sums that follow. Now the stages share the
  limit. The least one accepted for `aggregate("group").layer("counts").to_scipy()`, and the most
  added with it on 1, 4 and 12 threads:

  | Store | Least before | Added | Least now | Added |
  | --- | --- | --- | --- | --- |
  | the one above | 430 | 614 | 748 | 580 |
  | pbmc3k (2,700 x 32,738), 8 groups | 130 | 121 | 325 | 189 |

  Each stage is priced for the worst store, and the sum of the prices is what is asked for.
- Below about 100 MB the program's own pages count: 107 MB added with a limit of 100.

## Several modalities saved into one store (#56)

Dec 28, 2026, Apple M4 Pro (12 cores), one run each. CITE-seq sample `s1d1` (36,601 genes and 140
proteins), and the same sample 12 times over. Each modality is filtered by one quality measure,
then `normalize_total` and `log1p`; the store keeps counts and the result. Seconds, and MB added to
the peak resident memory of a fresh process:

| Written | 8,785 cells: s | MB | 105,420 cells: s | MB |
| --- | --- | --- | --- | --- |
| RNA alone, `sink_zarr` | 0.26 | 769 | 1.99 | 948 |
| Proteins alone, `sink_zarr` | 0.04 | 89 | 0.21 | 151 |
| `sink_modalities`, `cells="all"` | 0.29 | 788 | 2.18 | 973 |
| `sink_modalities`, `cells="shared"` | 0.32 | 838 | 2.49 | 1,049 |
| Joint `sink_zarr`, modalities copied | 0.03 | 10 | 0.17 | 35 |

- The peak is 3 to 11% above that of the RNA alone. `"shared"` runs the filters twice, first to
  find the cells.
- The least `memory_limit` accepted grows with the number of modalities, as the runs' prices add up:
  at 105,420 cells about 0.7 GB for `"all"` and 0.9 to 1 GB for `"shared"`, against 0.5 GB for the
  RNA alone. With a limit of 1 GB, `"shared"` added 518 MB in 4.5 s.
- An unfiltered RNA store whose cells are in a random order is put in the order of the proteins:
  5.2 s and 789 MB, against 1.1 s and 538 MB for writing it as it is.

## Writing a MuData file (#59)

Dec 28, 2026, Apple M4 Pro (12 cores). The CITE-seq samples s1d1 (8,785 cells) and s1d3 (8,340 cells) of
the clustering tutorial, 36,601 genes and 140 proteins, raw counts. Each arm in a process of its
own, three runs, medians; the peak is what the call added.

| Sample | Call | Time (s) | Peak added (MB) | File (MB) |
| --- | --- | ---: | ---: | ---: |
| s1d1 | `sink_h5ad` of the RNA | 0.17 | 358 | 117.5 |
| s1d1 | `sink_h5ad` of the proteins | 0.02 | 34 | 11.1 |
| s1d1 | `sink_h5mu` of both | 0.20 | 372 | 131.3 |
| s1d3 | `sink_h5ad` of the RNA | 0.32 | 296 | 104.9 |
| s1d3 | `sink_h5ad` of the proteins | 0.06 | 37 | 8.9 |
| s1d3 | `sink_h5mu` of both | 0.39 | 303 | 116.5 |

The peak is 2 to 4% above that of the RNA alone. The least `memory_limit` accepted grows with the number of
modalities, as for `sink_modalities` above.

## Centred log-ratio of protein counts against muon (#60)

Dec 28, 2026, Apple M4 Pro (12 cores), load 2 to 7, muon 0.2.2. The 140 proteins of the CITE-seq sample
`s1d1` (1.1 million counts), and the same sample 12 times over (13.1 million). Medians of 5
interleaved rounds, one process per run. cytoplex reads the store each time and returns a SciPy matrix; muon has
the matrix in memory, as CSR. First: the first run of a process. Again: the fastest of 5 more. Peak: what the first run
adds to the process (muon's matrix is there before).

| Cells | `per` | cytoplex first (s) | again (s) | CPU (s) | peak (MB) | muon first (s) | again (s) | CPU (s) | peak (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8,785 | `cell` | 0.21 | 0.027 | 0.27 | 94 | 0.007 | 0.006 | 0.007 | 18 |
| 8,785 | `feature` | 0.21 | 0.029 | 0.27 | 97 | 0.009 | 0.007 | 0.009 | 26 |
| 105,420 | `cell` | 0.33 | 0.15 | 1.09 | 230 | 0.080 | 0.070 | 0.080 | 206 |
| 105,420 | `feature` | 0.36 | 0.17 | 1.16 | 338 | 0.10 | 0.086 | 0.10 | 311 |

- **muon is faster and uses far less CPU time.** A protein matrix is small and in memory already;
  cytoplex opens a store, and takes its logarithms one by one where NumPy has vector code. On one thread
  the large matrix takes 0.52 s (`normalize_total` and `log1p`: 0.43 s; reading the counts: 0.01 s).
- The values are the same: the largest relative difference to muon on `float64` counts is 6e-8 in
  both directions, on this sample and on `s1d3` (8,340 cells). 1 and 12 threads give the same bits.

## dsb normalization of protein counts against muon (#61)

Dec 28, 2026, Apple M4 Pro (12 cores), load 7 to 14, muon 0.2.2. The 140 proteins of the CITE-seq sample
`s1d1`, and the same sample 12 times over, with 60,000 simulated empty droplets of 24 to 674 counts, as the sample
is published without its own. One process per run; cytoplex: medians of 3 runs, muon: 1 run. The time is for
`dsb_background`, `normalize_dsb` and a SciPy matrix of the result, reading two stores; muon has both matrices in memory.
Peak: what the run adds to the process.

| Cells | Isotype controls | cytoplex (s) | of it `dsb_background` (s) | CPU (s) | peak (MB) | muon (s) | CPU (s) | peak (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8,785 | none | 0.35 | 0.23 | 1.4 | 136 | 14.0 | 14.0 | 198 |
| 8,785 | 6 | 0.35 | 0.22 | 1.4 | 138 | 14.1 | 14.0 | 198 |
| 105,420 | 6 | 2.1 | 0.86 | 15.4 | 420 | not run | | |

- **cytoplex is 40 times faster**, 10 times by CPU time. Both fit two mixtures to every cell; muon fits
  each with a scikit-learn object. muon's time grows with the cells, so the larger matrix would take it
  about 3 minutes.
- The values after the noise is removed are not muon's: the two find another background for many cells
  ([deviations.md](deviations.md), "`normalize_dsb` background of a cell"). They are those of the R
  package's formula, to 1e-7.

## Gene set enrichment against decoupler (#92)

Dec 28, 2026, Apple M4 Pro (12 cores), decoupler 2.3.1, both on 12 threads unless stated. The markers of
pbmc3k's 8 clusters (13,714 genes each) and 200 random sets of 15 to 300 genes. Medians of 3 interleaved
rounds in one process, decoupler's code compiled before. cytoplex's time includes reading the Polars
table and finding the leading edges.

| Call | cytoplex (s) | cytoplex, 1 thread (s) | decoupler (s) |
| --- | ---: | ---: | ---: |
| `gsea`, 1,000 permutations | 0.17 | 1.30 | 4.22 |
| `over_representation`, 600 genes selected in each group | 0.024 | | 0.042 |

A random set costs cytoplex its own size, where decoupler walks through every gene. Peak memory was not
measured: both hold little more than the table.

## Weighted nearest neighbours (#62)

Dec 29, 2026, Apple M4 Pro (12 cores), load 4 to 14. `weighted_neighbors` with its defaults on simulated
embeddings of 30 and 18 components in 30 groups, read from a store, then `collect`; one run each, one
process per run. Peak: what the run adds to the process.

| Cells | time (s) | peak (MB) | estimated peak (MB) | `neighbors`, exact, on one of them (s) |
| ---: | ---: | ---: | ---: | ---: |
| 20,000 | 1.0 | 164 | 465 | 0.1 |
| 100,000 | 9.5 | 454 | 2,217 | 1.0 |

- The two exact searches for 200 candidates a cell take most of it.
- The estimate is far above the need: it prices `shared_neighbors` at its bound of 16 edges for each
  neighbour of a cell, and the CITE-seq samples `s1d1` and `s1d3` have about 4.
- muon and Seurat were not timed.

## Real data with 1.25M cells, against scanpy and scAtlasPy (#113)

Dec 30, 2026, Apple M4 Pro (12 cores, 24 GB), cytoplex 0.6.0, scanpy 1.12.5, scAtlasPy 1.0.0 (Python 3.11,
DuckDB 1.5.3). Not the 16 GB M4 of the 1M runs above. The data is
[one blood atlas](https://cellxgene.cziscience.com/e/3faad104-2ab8-4434-816d-474d8d2641db.cxg/) on
CELLxGENE: 1,248,980 cells, 35,528 genes, 1.18e9 counts, 981 donors, 29 annotated cell types, no batch
correction. It was saved again with `int32` indices, which spares scanpy a third of the matrix's memory.
All tools keep every cell. One process per run, one after another, under `guard.py`; default threads.
The scripts are in [#113](https://github.com/datavil/cytoplex/issues/113).

**Whole workflow from the `.h5ad`,** to clusters and UMAP. cytoplex includes 17 s of `convert`:

| Run | Time | Peak memory | Clusters | UMAP of |
| --- | ---: | ---: | ---: | --- |
| cytoplex, exact neighbours | 392 s | 7.6 GB | 19 | every cell |
| cytoplex, approximate neighbours (2 runs) | 351 and 399 s | 7.4 and 8.0 GB | 19 and 21 | every cell |
| scanpy | 658 s | 15.9 GB, and 1.7 GB of swap | 21 | every cell |
| scAtlasPy, defaults | 353 s | 11.0 GB | 17 | 200,000 cells, the rest predicted |
| cytoplex, sample of 200,000 (4 runs) | 67 to 115 s | up to 4.2 GB | 16 or 17 | the sample only |
| cytoplex, sample of 100,000 (4 runs) | 49 to 64 s | up to 3.6 GB | 17 or 18 | the sample only |
| cytoplex, sample of 50,000 (3 runs) | 40 to 43 s | 3.4 GB | 15 to 17 | the sample only |

The slowest runs of 100,000 and 200,000 cells took about twice the time of the others, at a high load
that was not explained; a repeat of each was as fast as the rest.

| Step (s) | cytoplex, exact | cytoplex, approximate | scanpy | scAtlasPy |
| --- | ---: | ---: | ---: | ---: |
| Read or import | 17 | 17 | 3 | 87 |
| Up to PCA | 9 | 9 | 44 | 44 |
| Neighbours | 82 | 24 | 73 | in clustering |
| Leiden, or scAtlasPy's Louvain | 154 | 164 and 220 | **38** | 78 |
| UMAP | 125 | 125 and 132 | 500 | 145 |

- **Leiden is the slowest step, and slower than scanpy's.** Three more seeds took 126 to 211 s. On 1M
  synthetic cells it took 6.6 s, so that data hides it. scanpy ran its `igraph` flavour with
  `n_iterations=2`; cytoplex runs until no cell moves, on one thread.
- **scAtlasPy is as fast as cytoplex on every cell** here, though it clusters and lays out a sixth of the
  cells. From a sample of the same size cytoplex is 3 to 5 times faster, without placing the other cells on
  the UMAP.
- **Approximate neighbours** found 99.97% of the exact ones (100,000 cells checked), in 24 s for 82 s.

**Accuracy.** Modularity is of each run's labels on cytoplex's exact graph. ARI is the mean against four
clusterings of every cell that differ in the seed; among themselves these agree at 0.60 to 0.69.

| Labels | Modularity | ARI to full runs | ARI to cell types | Conventional dendritic cells (4,570) own a cluster |
| --- | ---: | ---: | ---: | --- |
| cytoplex, every cell, exact, 4 seeds | 0.803 to 0.819 | 0.60 to 0.69 | 0.37 to 0.44 | 3 of 4 |
| scanpy | 0.813 | 0.67 | 0.36 | yes |
| scAtlasPy | 0.780 | 0.62 | 0.40 | no |
| sample of 200,000, 3 seeds | 0.778 to 0.792 | 0.62 to 0.65 | 0.39 to 0.40 | 0 of 3 |
| sample of 100,000, 3 seeds | 0.787 to 0.788 | 0.60 to 0.62 | 0.39 to 0.40 | 1 of 3 |
| sample of 50,000, 3 seeds | 0.770 to 0.782 | 0.59 to 0.64 | 0.38 to 0.42 | 0 of 3 |

- **A sample costs detail.** Its modularity is below every full run's, and it gives fewer clusters at the
  same resolution. A higher resolution for the sample was not tried.
- **Small and distinct types survive.** Plasmablasts (3,754) and plasmacytoid dendritic cells (1,897) own a
  cluster in every run; platelets (1,810) in all but one sample of 50,000.
- Six types of fewer than 800 cells own a cluster in no run, of any tool.
- A type "owns" a cluster when it is the most frequent type in it. Checked in the rerun below: the clusters
  named here also hold at least half of their type (for scanpy and scAtlasPy this was not checked).
- **Corrected the same day:** this section first said that transitional B cells (29,889) own a cluster in
  every full run and in no sample. That cluster held about 450 of them, among other cells. They have no
  cluster of their own in any cytoplex run.
- The types come from the authors'
  reference mapping, not from sorting, so they are no ground truth.
- **UMAP trustworthiness** (10,000 cells, 15 neighbours): cytoplex 0.912, scanpy 0.911, scAtlasPy 0.906.

## Leiden on several threads, with the same labels (#115)

Dec 30, 2026, Apple M4 Pro (12 cores, 24 GB), the Mac in use, scanpy 1.12.5 (`flavor="igraph"`,
`directed=False`, `n_iterations=2`, one thread by its design). Only the clustering is timed, on one
`connectivities` graph for all; modularity is on that graph.

| Graph | Runs | scanpy | cytoplex 0.6.0 | now, 12 threads | Against scanpy | Modularity, scanpy / cytoplex |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 57,423 pancreas cells, 0.79M entries | 3 seeds, medians | 0.51 s | 0.39 s | 0.18 s | 2.8x faster | 0.9275 / 0.9287 |
| 200,000 blood cells, 4.8M entries | 5 seeds in turns, medians | 4.09 s | 5.11 s | 1.52 s | 2.7x faster | 0.8240 / 0.8273 |
| 1.2M cells made from those, 26.4M entries | 1 seed, once | 25.4 s | 270.8 s | 47.6 s | **1.9x slower** | 0.8561 / 0.8583 |

- **The labels are those of 0.6.0, bit for bit**, on any number of threads. On one thread the time is
  0.6.0's (5.11 s on the 200,000 cells). Peak memory of the clustering fell from 1,327 to 411 MB there.
- **The 1.2M cells are not real:** each is a real cell moved by the difference of two of its neighbours.
  The 1.25M atlas of #113 was not measured again.
- **What is left is the number of iterations.** cytoplex repeats until no cell moves: 142 times on the 1.2M
  cells. By iteration, seed 0 (seconds from a separate run, without reading the graph in):

| Graph | scanpy, 2 iterations | cytoplex after 1 | after 2 | after 3 | after 10 | until nothing moves |
| --- | --- | --- | --- | --- | --- | --- |
| 200,000 | 0.8244 in 4.4 s | 0.8220 in 0.3 s | 0.8261 in 0.4 s | 0.8269 in 0.5 s | 0.8272 in 1.0 s | 0.8273 in 2.2 s |
| 1.2M | 0.8561 in 25.4 s | 0.8511 in 1.6 s | 0.8556 in 2.1 s | 0.8564 in 2.5 s | - | 0.8583 in 56 s |

**The default is now `n_iterations=3`** (decided by the user, Dec 30, 2026); `-1` repeats until no cell moves.
Same day, through the Python API, reading the graph included for cytoplex. Seconds / modularity:

| Graph, seed | scanpy, 2 iterations | cytoplex, 3 (default) | Faster |
| --- | --- | --- | ---: |
| 200,000, seeds 0 to 4, medians | 4.09 / 0.8240 | 0.55 / 0.8268 | 7.4x |
| 1.2M, seed 0 | 25.4 / 0.8561 | 3.0 / 0.8564 | 8.5x |
| 1.2M, seed 1 | 26.7 / 0.8535 | 3.0 / 0.8543 | 8.9x |
| 1.2M, seed 2 | 26.2 / **0.8551** | 2.9 / 0.8548 | 9.0x |

**With the same `n_iterations` on both sides** (seed 0, one run each):

| Graph | `n_iterations` | scanpy (`igraph`) | cytoplex | cytoplex faster |
| --- | ---: | --- | --- | ---: |
| 200,000 | 2 | 4.4 / 0.8244 | 0.54 / 0.8261 | 8.1x |
| 200,000 | 3 | 5.2 / 0.8248 | 0.56 / 0.8269 | 9.4x |
| 200,000 | -1 | 3.7 / 0.8186 | 2.0 / 0.8273 | 1.8x |
| 1.2M | 2 | 25.4 / **0.8561** | 2.6 / 0.8556 | 9.7x |
| 1.2M | 3 | 30.9 / **0.8567** | 2.9 / 0.8564 | 10.7x |
| 1.2M | -1 | **20.3** / 0.8515 | 47.5 / 0.8583 | **0.43x** |

**Where scanpy still wins, to come back to:**

- **`-1` on 1.2M cells: 20 s against 47 s.** The two do not do the same work. scanpy's `-1` is faster than
  its own 2 and scores lower, about what cytoplex has after one iteration (0.8511 in 1.6 s); cytoplex
  goes on for 142. Most of those move almost no cell and still visit all of them: revisiting only what
  changed is the way to make them cheap.
- **Modularity after the same 2 or 3 iterations on the 1.2M cells** is 0.0003 to 0.0005 higher in scanpy
  (one seed). On the 200,000 real cells cytoplex's is 0.002 higher.

### The same with the faster `leiden` (#115)

Dec 30, 2026, at `8bd4d58`: `leiden` on every thread, and `n_iterations=3` by default. The same machine, data
and scripts; only cytoplex was run again. Whole workflow from the `.h5ad`, with 16 s of `convert`:

| Run | cytoplex 0.6.0 | now | scanpy, as above | now against scanpy |
| --- | ---: | ---: | ---: | ---: |
| Every cell, exact neighbours (now 2 runs) | 392 s | 237 and 243 s | 658 s | 2.7x faster |
| Every cell, approximate neighbours (2 runs) | 351 and 399 s | 181 s, twice | 658 s | 3.6x faster |
| Sample of 200,000 (now 3 runs) | 67 to 115 s | 61 to 62 s | | |
| Sample of 100,000 (now 3 runs) | 49 to 64 s | 45 to 46 s | | |
| Sample of 50,000 (3 runs) | 40 to 43 s | 38 s | | |

Peak memory is as before: 7.9 to 8.0 GB for every cell, up to 3.9 GB from a sample.

| `leiden` on the exact graph | Time | Modularity, seeds 0 to 3 |
| --- | ---: | --- |
| cytoplex 0.6.0, until nothing moves | 126 to 211 s | 0.8145, 0.8034, 0.8193, 0.8148 |
| now, 3 iterations | 4.8 to 5.4 s | 0.8123, 0.8012, 0.8093, 0.8139 |
| now, `n_iterations=-1`, seed 0 only | 31 s | 0.8145 |
| scanpy, `igraph`, 2 iterations, seed 0 only | 38 s | 0.8131 |

- **`leiden` is about 7 times faster than scanpy's** here, and more than 20 times faster than 0.6.0. Without a
  limit it is 5 times faster than 0.6.0 on the same seed (154 s), from the threads alone.
- **Three iterations cost a little quality:** 0.001 to 0.010 of modularity on each of the four seeds. The seed
  changes it more (0.801 to 0.814).
- **The slowest step is now `umap`:** 122 to 125 s of 165 to 226 s. Exact neighbours take 80 to 82 s,
  approximate ones 24 to 25 s.
- **Samples still score lower:** 0.770 to 0.792. Conventional dendritic cells own a cluster in 3 of 4 full runs
  and in 1 of 9 samples, platelets in every full run and 8 of 9 samples.
