# cytoplex vs scanpy: basic workflow

The scripts behind [performance.md](../../performance.md). Not the 10.3 suite: one-off
timing scripts, run by hand.

| Script | What it does |
|---|---|
| `make_data.py N OUT.h5ad [--stream]` | Seeded synthetic counts: N cells × 20,000 features, 8 clusters, ~7% nonzero, 13 `MT-` features; `--stream` writes block by block with the same values (12.1: 1M cells is 1.42 billion nonzeros, 11.5 GB, more than fits in memory twice) |
| `run_scanpy.py IN.h5ad OUT.h5ad [--threads N] [--warmup CELLS]` | The workflow in scanpy; prints seconds and peak RSS per step as JSON. `--threads` caps numba, BLAS, OpenMP and `n_jobs`; `--warmup` first runs the workflow on that many cells in the same process (compiles numba out of the timed run) |
| `run_cytoplex.py IN.h5ad STORE OUT SEARCH` | `cp.convert`, then the same workflow as one plan run by `sink_zarr`; `SEARCH` is `exact` or `approximate` |
| `cytoplex_breakdown.py STORE OUT [--with-umap]` | Runs the cytoplex plan cut after each step; prints cumulative seconds |
| `cytoplex_steps.py STORE OUT [--threads 1,4,10] [--repeats 3] [--with-write] [--search exact\|approximate] [--device cpu\|wgpu\|auto] [--sink zarr\|h5ad] [--only-write] [--until STEP]` | Per-step seconds and peak RSS (task 10.8): each `cytoplex_breakdown.py` prefix streamed to nowhere (`_execute`) in a fresh process, median of the repeats, steps as differences; `write` is the full `sink_zarr` (or `sink_h5ad`) minus the UMAP prefix; `--device` ends each prefix with `on(device=...)` (12.1: `auto` runs the Metal kernels where they exist; strict `wgpu` refuses the steps without one, CP-E501); `--until pca` stops after that prefix (12.10: preprocessing alone) |
| `compare_labels.py SCANPY.h5ad CYTOPLEX_STORE` | Cells kept, Leiden clusters and the ARI between the two outputs, aligned by cell ID |
| `measure.py SCRIPT ARGS...` | Runs a script and prints its peak RSS in MB (bytes on macOS, kilobytes on Linux) |
| `pca_timing.py STORE WORK` | cytoplex's PCA alone (on the HVG store it writes to `WORK` once) and in the workflow, input held vs streamed, at 1, 4 and 10 threads; checks the embeddings are bit-identical (task 5.12). `--cases stage` times PCA alone with no sink (`_execute`), the stage 5.15 measures |
| `thread_scaling.py STORE WORK` | Preprocessing (streamed to nowhere), QC through PCA and PCA alone at 1, 4 and 10 threads (`--threads`); speedups and bit checks across thread counts (task 5.13) |
| `pca_scanpy.py IN.h5ad [--cytoplex WORK/cytoplex_pca.npy]` | scanpy's `pp.pca` alone on the same HVG matrix, threads capped by threadpoolctl; compares cytoplex's embedding |
| `metacells.py STORE [--seeds 10] [--threads N]` | Task 6.16: cytoplex's `metacells` (e-means, 3 epochs) against scikit-learn's Lloyd at 25 iterations, k = n/50 and n/200, mean training MSE and median seconds over the seeds; checks the result is bit-identical at 1, 4 and all threads |
| `harmony.py prepare DIR` / `harmony.py run cytoplex\|harmonypy DIR --cells N --threads T [--load-only]` | Task 6.21: the two tutorial samples' PCA (17,041 cells) and it tiled six times with noise (102,246); one Harmony correction per process, cytoplex's `harmony_integrate` or harmonypy's `run_harmony` (`ncores` = threads), harmonypy's defaults, seed 0; time the arms under `interleave.py` |
| `diffusion.py prepare DIR` / `diffusion.py run cytoplex\|scanpy DIR --cells N --threads T [--load-only]` | Issue #41: `diffmap` (15 components) and `dpt` on one neighbour graph: pbmc3k's (2,700 cells), the one of `harmony.py`'s 17,041 cells (run its `prepare` first) or of 100,000 simulated cells along a tree; time the arms under `interleave.py` |
| `tsne.py run cytoplex\|scanpy\|openTSNE DIR --cells N --threads T [--load-only] [--save]` / `tsne.py quality DIR --cells N` | Issue #43: `tsne` with each tool's defaults on the PCA of `diffusion.py`'s three inputs (run its `prepare` first); `quality` gives the trustworthiness of the saved layouts; time the arms under `interleave.py`; openTSNE is not a dependency, put it on `PYTHONPATH` |
| `paga.py DIR --cells N [--resolution 1.0] [--repeats 5]` | Issue #44: `paga` on the graphs of `diffusion.py` (run its `prepare` first) and cytoplex's Leiden clusters, in turns with scanpy's on the same graph and labels; prints the median seconds and the largest difference |
| `run_cytoplex_timed.py STORE OUT [--threads N] [--search ...] [--device ...]` | Task 12.1: the full plan once by `sink_zarr`, split by step from the store's `provenance.json` node timings (fused per-cell steps and the writes fall under the sink node); for 1M cells, where `cytoplex_steps.py`'s prefixes would take hours |
| `extra_steps.py read\|rank\|metacells ...` | Task 12.1: `cp.convert` against `read_h5ad`; `rank_genes_groups` (t-test, Wilcoxon) on each tool's own processed output; cytoplex's `metacells`; fresh processes, median time, peak RSS |
| `neighbor_recall.py EXACT_CYTOPLEX_OUT SCANPY_OUT.h5ad [APPROXIMATE_CYTOPLEX_OUT]` | Task 12.1: per-cell kNN recall of scanpy's and cytoplex's approximate graphs against cytoplex's exact graph (mean, minimum, cells below 0.5 and 0.9); 12.1: performance.md, "kNN recall at 50k" |
| `guard.py [--rss-mb] [--swap-mb] [--timeout] -- COMMAND` | Task 12.1: runs a command under a memory watchdog (macOS swaps instead of failing) and records how far it got: status, sampled peak RSS, swap growth, the last progress lines |
| `hotspots.py PROFILE.json.gz [--stage NAME=REGEX ...]` | Task 12.1: top self-time functions of a `samply` profile, overall and per stage, weighted by thread CPU time |
| `interleave.py --arm NAME=COMMAND ... [--repeats 5] [--out runs.json] [--lock PATH] [--max-load-swing 3]` | Fair timing on a busy machine (AGENTS.md, "Timing on a busy machine"): the arms run interleaved round by round under an exclusive lock, each child's wall and CPU time (`wait4`) and peak RSS recorded, with the load and the busiest other process logged per run; prints medians and ratios to the first arm as a Markdown table |
| `cytoplex_sink.py STORE OUT --sink zarr\|h5ad\|none [--threads N]` | Task 12.8: cytoplex's sinks alone on the workflow's output store (`counts` as the default layer); `none` streams the same plan to nowhere, so a sink's cost is its `interleave.py` arm minus `none`'s |
| `scanpy_write.py SOURCE.h5ad OUT --format h5ad\|zarr\|none [--threads N]` | Task 12.8 (5.24's rule): anndata writing the same content as cytoplex's sink (read from cytoplex's `sink_h5ad` of the workflow, untimed): `write_h5ad` uncompressed or `write_zarr` with zstd level 3; `none` reads only |
| `measure_12_1.sh DATA 50k\|1m\|profile` | Task 12.1: every timed run and profile behind performance.md's 12.1 table, with the load average logged before each |

scanpy, leidenalg and scikit-learn are in the dev environment (`uv sync`, which also
builds the release extension), so one environment runs both sides. The full workflow
per step (task 10.8; put the data on a disk with room, not `/tmp`):

```bash
uv run python make_data.py 50000 synthetic_50000.h5ad
uv run python measure.py run_cytoplex.py synthetic_50000.h5ad store.cpx out_cytoplex.cpx exact
uv run python cytoplex_steps.py store.cpx tmp.cpx --threads 1,4,10 --repeats 3 --with-write
uv run python cytoplex_steps.py store.cpx approx.cpx --threads 1,4,10 --with-write --search approximate
NUMBA_CACHE_DIR=$(mktemp -d) uv run python run_scanpy.py synthetic_50000.h5ad cold.h5ad --threads 1
uv run python run_scanpy.py synthetic_50000.h5ad out_scanpy.h5ad --threads 1 --warmup 6000
uv run python compare_labels.py out_scanpy.h5ad tmp.cpx
```

`--warmup` needs more than 4,096 cells, or scanpy's neighbours take the brute-force path
and pynndescent stays uncompiled; even so, the first warm run in a fresh numba cache
still compiled part of it (31.6 s against 9.8 s), so take the median of three.

PCA alone (task 5.12; peak memory with `/usr/bin/time -l`; before 10.8, `measure.py`
divided macOS's byte count as if it were Linux's kilobytes):

```bash
uv run python pca_timing.py store.cpx work
uv run python pca_timing.py store.cpx work --cases stage --threads 1,2,4,10 --repeats 5
uv run python thread_scaling.py store.cpx work --threads 1,2,4,10
uv run python pca_scanpy.py synthetic_50000.h5ad --cytoplex work/cytoplex_pca.npy
```

A cold scanpy run (empty numba cache) spends about 27 s compiling numba code, nearly
all of it in neighbours; report it beside the warm runs.

Task 12.1, every step at 50k and 1M cells with the release extension built with the Metal
kernels (`DATA` on a disk with about 30 GB free; the script's header has the build command):

```bash
bash benchmarks/scanpy_workflow/measure_12_1.sh DATA 50k
bash benchmarks/scanpy_workflow/measure_12_1.sh DATA 1m
uv run --no-project python benchmarks/scanpy_workflow/report_12_1.py DATA/raw
```
