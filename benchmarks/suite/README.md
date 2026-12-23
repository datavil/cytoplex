# cytoplex benchmark suite (task 10.3, issue #78)

One command measures cytoplex against scanpy (and rapids-singlecell where CUDA exists), in
time and peak memory: the **workflow** (basic clustering, per step, at increasing sizes), the
**steps** (imports, exports, small reads, group tests, `concat`, metacells, on data of
several shapes and sizes) and the Rust kernel benches (criterion). Nothing is timed whose
result was not the other tool's. It writes a Markdown table, compares cytoplex's numbers with
a stored baseline and exits non-zero on a regression or a wrong result.

```bash
uv run python benchmarks/suite/suite.py                     # pbmc3k + 10k, 1 and 4 threads, compare
uv run python benchmarks/suite/suite.py --sizes 50k,100k --threads 1,4,10 --no-kernels
uv run python benchmarks/suite/suite.py --all               # everything but 1M cells: hours
uv run python benchmarks/suite/suite.py --all --million     # everything
uv run python benchmarks/suite/suite.py --steps concat,select --shapes cells-10k,skewed --threads all
uv run python benchmarks/suite/suite.py --smoke             # run by the full check: about a minute
uv run python benchmarks/suite/suite.py --clean             # delete the steps' inputs
uv run python benchmarks/suite/suite.py --update-baseline --provisional "why"
gh workflow run benchmarks.yml -f sizes=pbmc3k,10k          # the same command on a CI runner
```

Options of the steps: `--steps` (names of the table below, or `all`), `--shapes` (default
`cells-10k`), `--rounds` (default 5, median), `--no-limits`, `--timeout` (seconds per run,
1800), `--keep-free-gb` (60: refuses to write what would leave less disk space),
`--keep-million`. With `--steps` or `--shapes` and no `--sizes`, only the steps run.

Options: `--sizes` (`smoke`, `pbmc3k`, `10k`, `50k`, `100k`), `--threads` (comma list; `all`
is every core),
`--repeats` (default 3, median), `--tools` (`cytoplex,scanpy,rapids`), `--no-kernels`,
`--data-dir` (default `.cache/benchmarks`, gitignored), `--output` (default
`target/benchmarks/run-<UTC time>`), `--baseline` (default
`benchmarks/suite/baseline-<platform>.json`), `--update-baseline`, `--provisional NOTE`.
Exit status: 1 on a regression, 2 on a usage error, 3 when a command of the workflow or the
kernels fails, 4 when a result differed or a step failed (the rest still runs), 0 otherwise.
A run holds a lock on the machine, so two never time at once, and keeps a Mac from going to
sleep for lack of input; closing the lid still stops it.

## Sizes

| Name | Data | Use |
|---|---|---|
| `smoke` | `make_data.py 500`: 500 cells x 20,000 features | the full check (`--smoke`: cytoplex only, 2 threads, 1 repeat, no kernels, no baseline; and every step on small data) |
| `pbmc3k` | the pbmc3k fixture (`tests/fixtures`): 2,700 cells x 32,738 features | regression check (default) |
| `10k` | `make_data.py 10000` | regression check (default) |
| `50k` | `make_data.py 50000` (the 10.8 table in `performance.md`) | opt-in, about 10 minutes per thread count |
| `100k` | `make_data.py 100000`, 142M nonzeros | opt-in, the larger size: scanpy's peak RSS should be about twice the 50k run's 3.9 GB, so it needs a 16 GB machine with little else running |

`make_data.py` is seeded (8 clusters, about 7% nonzero, 13 `MT-` features). Each size's
`.h5ad` and converted cytoplex store are made once under `--data-dir/<size>`; delete that
folder to rebuild them. The convert time is recorded when it runs (`convert_seconds`)
but is not a step, as in 10.8.

## Steps (issue #78)

Every arm starts from files and does the whole job, reading included, in a fresh process
that first ran the same step on 600 cells (imports and numba's compiling are not timed).

| Name | cytoplex | Compared with |
|---|---|---|
| `convert_h5ad`, `convert_10x_h5`, `convert_10x_mtx` | `convert` | read, then `write_zarr` (compressed too) |
| `to_anndata`, `sink_h5ad` | from the store | `read_h5ad`; and `write_h5ad` |
| `scan_h5ad` | normalize, log1p, variable genes, PCA straight from the `.h5ad` | scanpy; the same plan on the store |
| `read_features`, `read_cells`, `read_cluster` | 5 features, 5 cells, one cluster, from the store | anndata in memory, and backed |
| `select` | a label and two genes | `sc.get.obs_df`, in memory and backed |
| `aggregate` | sums by cluster | `sc.get.aggregate` |
| `rank_t_test`, `rank_wilcoxon` | normalize, log1p, `rank_genes_groups` | scanpy |
| `deseq2` | `aggregate`, `differential_expression` | scanpy's sums, decoupler's filter, PyDESeq2 |
| `concat` | two `.h5ad` files into a store | `anndata.concat` and `write_zarr`; `concat_on_disk` |
| `metacells` | `metacells` on a stored embedding | scikit-learn's k-means |

- **Results first.** Matrices, IDs and labels must be equal; statistics, PCA and DESeq2 agree
  within the parity tolerances (`tests/parity/tolerances.toml`), p-values by their logarithm;
  metacells, which are other groups, by how tight they are. Every run is compared, and
  cytoplex's must have the same bits at every thread count and memory limit. An arm that
  differs gets no time and is listed under **Problems**.
- **In turn.** One run of each tool per round, each round starting with another. Runs during
  which the load average moved by more than 3 are not in the median, if others are left.
- **Memory.** `peak MB` is the whole process's, `added MB` what the call added to it.
- **Memory limits.** For each step that takes one, the least `memory_limit` accepted, checked
  by a run at it and one a byte below, against what the runs really add.
- **Growth.** With two or more of the `cells-*` shapes, time and memory per million entries.

| Shape | Cells x features | Entries, about | What it is |
|---|---|---|---|
| `cells-10k`, `cells-100k` | 10,000 and 100,000 x 20,000 | 400 a cell | sizes, at every thread count |
| `cells-1m` | 1,000,000 x 20,000 | 400 a cell, 3.5 GB | opt-in, under `guard.py`; its files are deleted after the run |
| `skewed` | 20,000 x 20,000 | | a few cells and features hold most counts |
| `sparse`, `dense` | 50,000 x 30,000, 10,000 x 2,000 | 0.1%, over 80% | |
| `panel`, `peaks` | 200,000 x 300, 3,000 x 200,000 | | many cells, very many features |
| `sorted`, `shuffled` | 60,000 x 5,000 | | the same cells by cluster and not: how many blocks a filter skips |

The shapes that are not sizes run on the largest thread count only. `shapes.py` makes them
from a seed under `--data-dir/shapes` (the folder's name holds a hash of the definition) and
keeps them until `--clean`.

## Method of the workflow (task 10.8's, not a copy of it)

The suite runs the scripts of [`../scanpy_workflow`](../scanpy_workflow/README.md),
each in fresh processes, and only collects what they print. The tools take turns, repeat by
repeat; after the first, both must have kept the same cells and their Leiden clusters agree
(adjusted Rand index of 0.9 or more, shown in the table), or no time is reported.

- **cytoplex:** `cytoplex_steps.py --with-write`: each plan prefix (QC + filters, + normalize
  and `log1p`, + HVG, + PCA, + neighbours, + Leiden, + UMAP) streamed to nowhere
  (`_execute`), median of `--repeats`, a step's time is its prefix's median minus the
  previous one's; `write` is the full plan's `sink_zarr` minus the UMAP prefix, and
  `total` is that full `sink_zarr` run. Peak RSS is each prefix process's peak (`total`:
  the largest). Exact neighbour search.
- **scanpy:** `run_scanpy.py --threads N --warmup CELLS` (warmed up in-process on the
  whole dataset), median of `--repeats` per step, for time. 10.8 warmed up on 6,000
  cells; at 10k cells that left part of pynndescent uncompiled and the timed neighbours
  took 46.8 s instead of 0.28 s, so the suite warms up on every cell. One cold run
  (empty `NUMBA_CACHE_DIR`) per thread count for peak RSS, since the warm-up leaves
  memory behind. `total` is read through write.
- **rapids-singlecell:** `run_rapids.py`, the same steps on the GPU, median of
  `--repeats`, host peak RSS (and the cupy pool's peak in `results.json`). It needs
  CUDA, which macOS lacks: where `rapids_singlecell` does not import or finds no CUDA
  device, the column is left out and the table says why (`> rapids-singlecell: skipped,
  ...`). Its neighbours are rapids' default (cuML brute force, exact), not scanpy's
  pynndescent; its `read` includes the copy to the GPU and its `write` the copy back. `run_rapids.py` has not yet run on a CUDA machine; check it there first.
- **Rust kernels:** `cargo bench -p cytoplex-exec --bench kernels` (criterion), the median
  per call of every bench this run wrote under `target/criterion`.

Golden rule 8 holds as in 10.8: same data, same steps and parameters, `float32` on both
sides, thread counts stated (scanpy capped through numba, OpenMP, BLAS and
threadpoolctl; numpy's Accelerate BLAS on macOS ignores the cap). The table names the
machine, commit and load average.

## Regression check

cytoplex's numbers only (scanpy's are the reference, not the code under test), per size,
thread count and step, against `baseline-<platform>.json`. Times are compared **through**
each step (the median of the plan prefix ending there, the sum of the steps up to it),
not step by step: a step is a difference of two medians and can be noise around zero,
or negative. A number regressed when it grew past both limits:

- time through a step: more than 1.25x and more than 0.1 s the baseline's,
- peak RSS: more than 1.15x and more than 25 MB the baseline's,
- a criterion kernel: more than 1.25x the baseline's median.

The absolute limits keep a 0.02 s prefix that doubles from failing the run. The thresholds live in
`benchmark_report.THRESHOLDS` (its tests check this page states them). The baseline is
compared only when it comes from the same platform, CPU model and core count; anything
else prints a notice and compares nothing (exit 0), as does a missing baseline. Numbers
the baseline lacks (a size or thread count it did not run) are counted in a notice and
not compared. A number the baseline has for a size, thread count or kernel set this run
measured, but this run lacks, is listed as `MISSING` and fails the run (exit 1): a
broken harness must not pass as "no regression". `--update-baseline` refuses a partial
run (it needs cytoplex, the kernels and at least `pbmc3k,10k`), so a baseline never silently
stops covering something.

`baseline-darwin-arm64.json` (Apple M4, 10 cores) is **provisional**: it was taken while
other builds ran beside it. Re-take it on a quiet machine at the start of task 12.1
with `--update-baseline` alone (no `--provisional`). A CI runner has no baseline yet: the manual workflow uploads its
`results.json`, which can be committed as that runner's baseline.

## Why not pytest-benchmark

The plan named `pytest-benchmark` for the Python side. It times a callable in one
process, so it cannot give per-step numbers from fresh processes, peak RSS per step, or
a scanpy column, and its compare checks time only. The suite reuses 10.8's scripts
instead; criterion stays for the Rust kernels.

## Files

| File | What it does |
|---|---|
| `suite.py` | the command: prepares data, runs the scripts, writes `results.json` and `results.md`, compares |
| `shapes.py` | the steps' data: made from a seed, cached, deleted |
| `step_tasks.py` | what each tool runs in each step, how results are compared; one run in one process |
| `steps.py` | rounds, checks, memory limits |
| `benchmark_report.py` | the table and the regression check (pure Python; tests in `tests/test_benchmark_suite.py` and `tests/test_benchmark_steps.py`) |
| `baseline-<platform>.json` | a stored `results.json` per machine |
