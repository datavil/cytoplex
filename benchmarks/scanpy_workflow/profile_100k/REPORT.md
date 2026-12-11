# cytoplex vs scanpy at 100,000 cells

Measured Dec 1–2, 2026 on main at `774ce35`.

**In short:** cytoplex runs a standard single-cell workflow 4.0–4.6× faster than scanpy at 4 and 10
threads and 1.7–1.8× faster on one thread. It uses 2.1–3.0× less peak memory and gives the
same clustering (ARI 1.0). cytoplex's gains come from neighbors, Leiden and UMAP. Its weak
spots are QC, HVG and PCA on one thread, which are on par with scanpy; it gains little
from 4 to 10 threads; and writing the output is slower, partly because cytoplex's output
holds more data.

## Setup

| | |
|---|---|
| Machine | Apple M4 (4 performance + 6 efficiency cores), 16 GB, macOS 27.2.1 |
| Versions | cytoplex 0.1.0 (release build, CPU only: `device="cpu"`), scanpy 1.12.5, anndata 0.13.4 |
| Data | `make_data.py 100000`: synthetic counts, 100,000 cells × 20,000 genes, 8 clusters, ~7% nonzero, 13 `MT-` genes; 99,758 cells pass QC |
| Workflow | QC filter → normalize + log1p → 2,000 HVG → PCA (50) → kNN (15, exact search in cytoplex) → Leiden → UMAP → write `.h5ad` |
| Threads | 1, 4 and 10 |

The machine was in normal use (Edge, Finder and others open), as
[AGENTS.md](../../../AGENTS.md) ("Timing on a busy machine") allows. The 1-minute load
average was logged before each run.

### How each number was measured

- **Per-step time and memory:** fresh processes, median of 3 runs. Peak memory is the
  highest resident memory the process had reached by the end of that step.
  - **cytoplex:** `cytoplex_steps.py --threads 1,4,10 --repeats 3 --with-write --sink h5ad`.
    Each step is the plan cut after that step, streamed to nowhere; a step's time is the
    difference between consecutive cuts.
  - **scanpy:** `run_scanpy.py --threads N --warmup 6000`, 3 runs per thread count
    (`scripts/scanpy_steps.sh`). The warm-up compiles the numba code before the timed
    run.
- **Whole workflow:** `interleave.py --repeats 5`. The four configurations run in turn,
  5 rounds, under the benchmark lock. Each run is one fresh process from start to
  finish: cytoplex from its store (`scripts/cytoplex_full.py`), scanpy from the `.h5ad`. Wall
  time, CPU time (`wait4`) and peak memory were recorded. No run was dropped.

## Per step

"cytoplex faster" is scanpy's time divided by cytoplex's. A value below 1 means cytoplex is slower.
cytoplex has no read step: the store is read lazily, inside the steps.

### 1 thread

| Step | cytoplex (s) | scanpy (s) | cytoplex faster | cytoplex peak (MB) | scanpy peak (MB) |
|---|---|---|---|---|---|
| read | — | 0.31 | — | — | 1,706 |
| qc_filter | 1.25 | 1.07 | 0.86× | 313 | 4,276 |
| normalize + log1p | 0.40 | 0.48 | 1.2× | 500 | 4,571 |
| hvg | 1.25 | 1.24 | 1.0× | 1,597 | 5,457 |
| pca | 3.93 | 3.75 | 0.96× | 1,814 | 5,534 |
| neighbors | 3.69 | 11.12 | 3.0× | 1,880 | 5,757 |
| leiden | 0.19 | 1.43 | 7.5× | 1,965 | 5,757 |
| umap | 17.58 | 27.03 | 1.5× | 2,121 | 5,757 |
| write | 0.68 | 0.27 | 0.40× | 2,222 | 5,757 |
| **total** | **28.96** | **49.03** | **1.7×** | **2,222** | **5,757** |

### 4 threads

| Step | cytoplex (s) | scanpy (s) | cytoplex faster | cytoplex peak (MB) | scanpy peak (MB) |
|---|---|---|---|---|---|
| read | — | 0.29 | — | — | 1,704 |
| qc_filter | 0.46 | 0.83 | 1.8× | 785 | 5,249 |
| normalize + log1p | 0.18 | 0.35 | 1.9× | 955 | 5,249 |
| hvg | 0.61 | 1.20 | 2.0× | 2,289 | 5,820 |
| pca | 1.42 | 3.84 | 2.7× | 2,542 | 5,820 |
| neighbors | 1.31 | 9.99 | 7.6× | 2,589 | 5,820 |
| leiden | 0.35 | 1.44 | 4.1× | 2,565 | 5,820 |
| umap | 6.70 | 27.13 | 4.0× | 2,769 | 5,820 |
| write | 0.52 | 0.27 | 0.51× | 2,793 | 5,820 |
| **total** | **11.55** | **45.49** | **3.9×** | **2,793** | **5,820** |

### 10 threads

| Step | cytoplex (s) | scanpy (s) | cytoplex faster | cytoplex peak (MB) | scanpy peak (MB) |
|---|---|---|---|---|---|
| read | — | 0.33 | — | — | 1,706 |
| qc_filter | 0.35 | 0.82 | 2.3× | 626 | 5,250 |
| normalize + log1p | 0.13 | 0.34 | 2.6× | 813 | 5,250 |
| hvg | 0.58 | 1.06 | 1.8× | 1,843 | 5,958 |
| pca | 1.04 | 3.84 | 3.7× | 1,993 | 5,958 |
| neighbors | 0.98 | 9.69 | 9.9× | 2,135 | 5,958 |
| leiden | 0.40 | 1.45 | 3.6× | 2,168 | 5,958 |
| umap | 7.11 | 27.87 | 3.9× | 2,417 | 5,958 |
| write | 0.73 | 0.26 | 0.35× | 2,381 | 5,958 |
| **total** | **11.32** | **45.60** | **4.0×** | **2,417** | **5,958** |

The machine was busier during the cytoplex per-step runs (load 5.2–7.7) than during scanpy's
(load 2.1–3.4), so cytoplex's per-step times are on the pessimistic side. The
whole-workflow results below ran both tools in turn under the same load.

In scanpy's first 1-thread run the numba code was not yet fully compiled, despite the
warm-up: neighbors took 32.0 s against 10.9–11.1 s in the next two runs. The median of 3
excludes it.

## Whole workflow, run in turn

| Configuration | Wall (s) | CPU (s) | Peak memory (MB) | cytoplex faster | cytoplex memory saving |
|---|---|---|---|---|---|
| cytoplex, 10 threads | 11.34 | 82.2 | 2,403 | 4.6× | 2.8× less |
| scanpy, 10 threads | 52.72 | 55.3 | 6,783 | | |
| cytoplex, 1 thread | 29.64 | 28.7 | 2,228 | 1.8× | 3.0× less |
| scanpy, 1 thread | 54.30 | 53.5 | 6,781 | | |

All 5 rounds were kept. The load before each run was 2.1–4.1.

These scanpy runs are slower and use more memory than its per-step runs (52.7 s vs
45.6 s at 10 threads) because they have no warm-up: they include Python imports and
loading numba's cached compiled code.

## Data in and out

| | cytoplex | scanpy |
|---|---|---|
| Getting the data in | `cp.convert` once: 2.2–2.4 s, 0.41 GB peak | `read_h5ad` on every run: 0.3 s, 1.7 GB |
| Input on disk | 209 MB store (5.5× smaller) | 1,147 MB `.h5ad` |
| Output `.h5ad` | 494 MB: `X`, `normalized` and `log1p` layers, the graph, PCA and UMAP | 206 MB: `X`, the graph, PCA, UMAP and `uns` |

cytoplex's write step is 2–3× slower than scanpy's, but it writes 2.4× more data: two extra
full-size layers. The comparison is not like for like. Writing only what scanpy writes
would show the real gap.

## Agreement

| Check | Result |
|---|---|
| Cells kept after QC | 99,758 in both |
| Leiden clusters | 8 in both |
| ARI between cytoplex and scanpy (all 99,758 cells) | **1.0** |
| cytoplex at 1 thread vs 10 threads | Identical Leiden labels and bit-identical UMAP |

The synthetic data has well-separated clusters, so an ARI of 1.0 here does not prove the
two tools agree on real data with less clear structure.

## API

| | cytoplex | scanpy |
|---|---|---|
| Model | Lazy: the steps are chained into a plan, and one sink call (`sink_h5ad(out, threads=N)`) runs it all, streaming the cells | Eager: each `sc.pp` / `sc.tl` call changes an AnnData object held in memory |
| Input | Its own store (`cp.convert` once from `.h5ad`) | `.h5ad`, loaded fully into memory |
| Threads | One argument per call | numba, BLAS and OpenMP settings (`run_scanpy.py` sets all of them) |
| Same result at any thread count | Yes, a design rule (R11), confirmed above | Not guaranteed |
| First-run cost | None | numba compiles on first use. A run with an empty cache spends tens of seconds compiling (about 27 s at 50k cells, mostly in neighbors) |

## What this shows

**Where cytoplex wins:**

- **neighbors:** 3.0× faster on 1 thread, up to 9.9× faster at 10 threads.
- **Leiden:** 3.6–7.5× faster.
- **UMAP:** 1.5× faster on 1 thread and about 4× faster with threads. At 7–18 s it is
  still cytoplex's largest single step: 61% of the total on 1 thread, 58–63% with threads.
- **Memory:** cytoplex's peak is 2.1–3.0× lower than scanpy's at every thread count. Its
  peak grows step by step; scanpy reaches 4.3–5.2 GB by the end of QC.
- **Thread use:** scanpy gains almost nothing from threads (49 s on 1 thread, about
  45.5 s at 4 and 10 threads). Its PCA and UMAP times barely change with threads.

**Where cytoplex is weak, and possible follow-ups:**

1. **Little gain from 4 to 10 threads.** The total goes from 11.55 s to 11.32 s. UMAP
   gets slower (6.70 → 7.11 s) and so does Leiden (0.19 s on 1 thread, 0.35 s at 4,
   0.40 s at 10). On an M4, threads 5–10 run on efficiency cores, which explains part
   of this.
2. **More CPU time with threads.** At 10 threads cytoplex uses 82 CPU-seconds for an 11 s
   run, against 29 CPU-seconds on 1 thread. Some of that is threads waiting rather
   than working.
3. **No gain on 1 thread for QC, HVG and PCA.** These steps are on par with scanpy
   (0.86–1.0×).
4. **Write.** It is 2.5–2.9× slower, but it writes the extra layers (see "Data in and
   out").

## Files

| Path | What it is |
|---|---|
| `results/cytoplex_steps.jsonl`, `results/cytoplex_steps.log` | cytoplex per step: one JSON line per thread count with the medians, and every repeat in the log |
| `results/scanpy_steps.jsonl`, `results/scanpy_steps.log` | scanpy per step: one JSON line per run (3 per thread count) with the load before the run |
| `results/e2e.md`, `results/e2e.json`, `results/e2e.log` | Whole workflow: `interleave.py`'s table, every run, and the per-run load and busiest other process |
| `scripts/scanpy_steps.sh` | The scanpy per-step runs |
| `scripts/cytoplex_full.py` | cytoplex's whole-workflow configuration |

Both scripts point at the data folder used here, `/Volumes/ZKT7/LIFE/dev/datavil/cytoplex-100k`.
To rerun them, change the path in each script and create the data first:

```bash
uv run python benchmarks/scanpy_workflow/make_data.py 100000 DATA/counts.h5ad
```

The data and output files (`counts.h5ad`, `store.cpx` and the output `.h5ad` files,
about 3.7 GB) are not copied here.
