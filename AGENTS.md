# AGENTS.md

Read this file fully before touching the code. It is the contract for every agent
(human or AI) working on **cytoplex**. The roadmap and task list live in
[Implementation Plan.md](Implementation%20Plan.md). Lessons learned live in
[memory/](memory/README.md).

## Vision

cytoplex is a lazy, streaming single-cell analysis library **written in Rust, used from
Python**.

- Chained methods build a plan; nothing reads the matrix until a terminal
  (`collect`, `sink_*`, `pull`, `select`, `to_*`) runs it.
- Rust does all the heavy work (storage, planning, execution, algorithms, GPU).
  Python is a thin, typed plan builder. Data crosses the boundary through Polars,
  NumPy or DLPack, with copy behaviour stated in every docstring.
- Results match scanpy and anndata on the reference fixtures, within the tolerances
  kept in one table (task 10.2).
- Performance target: beat scanpy and rapids-singlecell on equal work, in time and
  in peak memory. Any plan must run within a stated memory limit.
- The library is maintained by agents. Optimise for agent-friendliness (see below).

## Design rules (cite as R1-R12)

These are copied from the plan. Reviews and commit messages cite them by number.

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

If a change would break a rule, stop and ask the user. Rules change only by a
decision recorded in the plan.

## Task protocol

- An agent takes **one unblocked task**, finishes it until its **Done when** check
  passes, then ticks it and moves it, with its notes, to
  [Implementation Plan - Done.md](Implementation%20Plan%20-%20Done.md) (under its
  workstream, in ID order), adding its ID to that workstream's "Done" line in the plan.
- Start a task only when every task under its **Depends** is ticked (in the Done file).
- Task IDs such as `3.4` never change. New tasks take the next free number; dropped
  tasks stay, struck through.
- **One task = one commit on `main`.** No PRs. A task may be built on a worktree
  branch (see Orchestration), but it lands on `main` as one fast-forwarded commit and
  the branch is then deleted. Commit messages
  start with the ID: `[3.4] feature resolver`.
- **Push after every commit.** As soon as a task commit (or a maintenance or decision
  commit) is on `main`, run `git push origin main`, so no finished work sits only on
  one machine (decided by the user, Nov 11, 2026). Never force-push. If the push is
  rejected, stop and tell the user instead of rebasing or merging on your own.
- A task is done when its **Done when** check and its task checks pass (see "Task
  checks" below), not before. The full check ("Run the whole list" below) is not part of
  a task: it runs only when the user asks for it, and once before a release. CI (GitHub
  Actions) runs only on demand (`gh workflow run ci.yml`) and on `v*` release tags, not
  on every push (decided by the user, Nov 7, 2026). Where a **Done when** says "CI fails
  if ...", the check must be a command in `Run by CI`.
- If a task is unclear, add an open question under it in the plan instead of guessing.

## Orchestration (decided by the user, Nov 19, 2026)

- **Maestro.** When the user asks to work through the remaining plan items, the main
  session is the maestro and does not implement tasks itself. It starts one sub-session
  per plan item, one at a time: only one session builds, tests or measures on the machine
  (decided by the user, Dec 14, 2026; replaces the parallel runs of Nov 20). Each works in
  its own worktree, rebased onto `main` before its commit. The maestro lands a session only
  after it has fully finished (Done-when check, task checks, commit). Features and correctness come
  first: speed tasks wait for milestone M6 (plan section 12), which starts once M3 to
  M5 are done (decided by the user, Nov 21, 2026). The aim is a proof of concept that
  beats scanpy on an Apple Silicon Mac in time and peak memory, preferably many times
  over; other platforms are secondary, and their tasks (plan milestone "Later: other
  platforms") never hold Mac work back (decided by the user, Nov 27, 2026).
- **Version control.** Each sub-session works in its own git worktree on its own
  branch. When it is done, the maestro checks the result and merges it into `main`
  (rebase onto `main`, fast-forward, `git push origin main`), then removes the worktree
  and deletes the branch, local and remote. No stale worktrees or branches stay behind.
- **Performance.** Work that is critical for speed or memory is benchmarked against
  scanpy or Seurat (time and peak memory, under golden rule 8). The numbers go in
  [performance.md](performance.md) in the same commit, including the cases where cytoplex
  loses.
- **Timing on a busy machine (decided by the user, Nov 30, 2026).** The benchmark Mac
  is also the user's daily machine: never ask the user to close apps, and don't wait
  for a quiet machine. Time every comparison with
  `benchmarks/scanpy_workflow/interleave.py`:
  - the arms (before, after, scanpy) run interleaved round by round, at least 5 rounds,
    so background load falls on every arm alike;
  - CPU time (user + system) is recorded beside wall time;
  - the load and the busiest other process are logged per run, and a run whose load
    moved by more than 3 is dropped;
  - one lock file means only one session times at once, with no maestro "go" needed.

  Report the medians and the ratios between arms. Judge a stop condition on those
  ratios applied to the quiet baseline of task 12.1, and say so in `performance.md`.
  Run background builds and tests under `nice -n 10` (or `taskpolicy -b`).
- **Parity.** The results of workflows and functions are compared with scanpy or Seurat
  to check correctness. They are references, not ground truth. If you are confident in
  cytoplex's approach and the results still differ, ask the user, or start another agent to
  argue it out, before deciding. Record the outcome in [deviations.md](deviations.md).

## Bugs: open an issue, then resolve it (decided by the user, Dec 12, 2026)

Bugs found outside the task that introduced them are tracked as issues on
[datavil/cytoplex](https://github.com/datavil/cytoplex/issues), not as plan tasks.
(A bug that a task's own bug hunt finds is still fixed inside that task, golden rule 6.)

1. **Hunt.** A bug-hunter session looks for bugs and reports to the maestro. It edits no
   source, opens no issues and commits nothing.
2. **Confirm.** The maestro reproduces every reported bug itself on current `main`. What
   it cannot reproduce gets no issue. A known row in [deviations.md](deviations.md) is not
   a bug.
3. **Open an issue** per confirmed bug, after searching the existing ones
   (`gh issue list --state all --search ...`). Label it `bug`. The body has the
   reproduction, expected and actual behaviour, the `file:line` of the cause if known, the
   commit it was seen on, and its size (small or big). The repository is public: no
   private data, local paths or machine details. A security problem goes to the user
   first, not into a public issue.
4. **Resolve.** All small bugs (a local fix, no design choice) go to one session
   together; each big bug gets a session of its own. "Orchestration" above applies: own
   worktree and branch, one session at a time. A fix
   that needs a design decision waits for the user's answer, asked in the issue's terms.
5. **Land.** One issue = one commit on `main`, with a regression test that fails without
   the fix. The message starts with the issue number and closes it: `[#12] short summary`,
   and `Fixes #12` in the body. The task checks and the push rule are the same as for a task.
   After the push, check that the issue closed.

## Parity with scanpy (and when not to copy it)

The default is **parity with scanpy and anndata**: same results on the fixtures,
within the tolerance table, and the same meaning for the same parameters. But the
reference can be wrong or surprising (silent densification, order-dependent results,
in-place mutation, unseeded randomness). Do not copy those blindly. When the
reference output or behaviour looks wrong:

1. **Note it first.** Write down what looks wrong and how to reproduce it (in the commit
   message, and as a `memory/` entry if it is a lasting decision).
2. **Check a second implementation** (Seurat, rapids-singlecell, the original paper
   or reference package of the method) to see whether the behaviour is intended.
3. **Still unsure? Ask the user.** Do not decide a deviation on your own when it is
   not obvious.

**Record every deviation, no exceptions.** Any place where cytoplex gives different
results or semantics than scanpy or anndata gets a row in
[deviations.md](deviations.md), in the same commit that introduces it: big or small,
on purpose or a known gap left for later. Each row says what the reference does,
what cytoplex does, why, and when and by whom it was decided. Tolerances live in the
parity table (`tests/parity/tolerances.toml`, task 10.2), not in individual tests.

Parity covers results and semantics only. It does **not** cover API shape (the design
rules win: no `.X`, no in-place mutation) or code quality (type hints, docstrings and
error messages are held to the bar below, not the reference's).

## Golden rules

1. **Test everything before handing over. Not just smoke tests.** Run the
   task checks ("Task checks" below), the parity tests of what you changed and the
   task's **Done when** check yourself.
2. **Verify results, not just that code runs.** Compare against scanpy on the
   fixtures. When a task produces something visual (an embedding, a clustering),
   plot it and look at it.
3. **Be surgical.** Do exactly the task. If you must touch anything outside it,
   **ask the user first. Do not fix it directly.** Note it as an open question or a
   new task instead.
4. **Simple beats clever.** Modular, re-purposable, no overengineering. 20/80 rule:
   do the 20 percent of work that delivers 80 percent of the value first.
5. **Ask the user** when unsure or stuck on a choice. Do not guess on design decisions.
6. **Hunt your own bugs.** Read the whole diff as if it were faulty. Only for a change
   that could silently give wrong results or damage a store, start one `bug-hunter`
   (`.claude/agents/bug-hunter.md`, runs on Sonnet), once, on that diff. Fix what it
   confirms (surgically) and rerun the tests concerned (decided by the user, Dec 14, 2026).
7. **Record critical lessons** (an approach that works, or one that breaks things) as
   a file in `memory/` and add it to the index in [memory/README.md](memory/README.md).
8. **Never cheat benchmarks.** Same data, same work, same output on both sides, same
   precision (f32 vs f64), same thread count stated. Report time and peak memory
   honestly, including the cases where cytoplex loses.
9. **Format and test before every commit.** `cargo fmt --all`, `ruff format`,
   `ruff check --fix`. The task checks must pass at each commit.
10. Mindset of an industry lead: elegant yet robust. Robustness over flexibility.
11. **Share progress.** At each milestone that produces something to look at (an
    `explain()` tree, a parity table, a benchmark table, a plot), show it to the user.

## Naming and style

- Polars-style naming: full words, no abbreviations (`cell_index`, not `cell_idx`;
  `frame`, not `df`). Well-known terms are fine (`n`, `x`, `pca`, `knn`, `hvg`, `umap`,
  `qc`, `nnz`, `csr`). Polars frames are named `frame`.
- **Aliases (decided by the user, Dec 2, 2026, task 7.11).** Full words stay the rule.
  A short list of approved aliases may exist as thin delegates: `Atlas.hvg`
  (`highly_variable_genes`), `cytoplex.cell_col` and `cytoplex.feature_col` (`cell_column`,
  `feature_column`) and `Atlas.agg` (`aggregate`). An alias calls its original with the
  same signature and is never a second implementation; the full name is canonical
  everywhere the library prints a name (`explain()`, plan JSON, `repr`, errors,
  provenance, `llms.txt` order). Each alias has its own stub, an "Alias of ..."
  docstring and an example, and `tests/test_aliases.py` checks its signature against
  the original's. A new alias needs the user's approval.
- Rust: `rustfmt`, `clippy -D warnings`. Errors via `thiserror`, no `unwrap()` on
  user-controlled input. Functions return one type (use `Result`/enums, not
  shape-shifting). `unsafe` only in `cytoplex-exec` kernels and `cytoplex-gpu`, each block
  with a `// SAFETY:` note.
- Python: `ruff format`, `ruff check` with import sorting, polars over pandas.
  Functions return a single type (R3).
- Python type hints are **comprehensive**: every public and private function,
  parameter and return value, using precise types (`Literal[...]`, `X | None`, typed
  containers, `@overload` where the input type decides the output type), not `Any`
  unless truly unavoidable. Checked with `pyright --strict`.
- Python docstrings are **NumPy style** on every public function and class: summary,
  `Parameters` (with `type, default=...`), `Returns`, `Raises`, and `Examples`
  (runnable, checked as doctests). Every docstring that returns data says whether it
  copies.
- No em dashes in code, docs, or comments.

## Errors are first-class

Errors are part of the API, Rust style: typed, informative and solution-oriented.

- Every error has a stable `CP-Exxx` code registered in `errors.toml` (R10). The Rust
  enum and the Python classes are generated from it; never raise an unregistered error.
  To add one: add an entry to `errors.toml` (its header states the rules), run
  `uv run python scripts/error_registry.py`, return the new `CytoplexError` variant from
  Rust (`cytoplex_error`), and convert it in `cytoplex-py` with `errors::to_py_err`. CI fails
  on drift and on any error built outside the registry (`--check`).
- Every error says **what** was wrong, **where** (which method, argument, column,
  feature, layer or plan node), **what was accepted**, and **how to fix it** (a
  suggestion, close matches for typos: `unknown name 'CD3'; did you mean 'CD3E',
  'CD3D', 'CD3G'?`).
- Rust: one `thiserror` enum per crate boundary, variants with structured fields, no
  stringly-typed catch-alls. Never panic or `unwrap()` on user input.
- Python: specific exception classes under `CytoplexError`, each subclassing the matching
  builtin (`ValueError`, `TypeError`, `MemoryError`, ...) and each with a docstring.
- **Fail early.** Name, type and axis errors fire when the plan is built, before any
  data is read (R5, R6). Memory-limit errors fire before execution starts.
- Tests assert on the error code, the error type and the key parts of the message.

**Order of work:** implement and verify the feature first, but new code must not
leave a backlog: write hints, docstrings and coded errors as you go.

## Architecture (keep it this way)

| Path | Holds |
| --- | --- |
| `crates/cytoplex-error` | `CytoplexError`, generated from `errors.toml`; every crate returns it |
| `crates/cytoplex-store` | Zarr layout, tile I/O, importers |
| `crates/cytoplex-core` | Schema, expressions, name resolver, handles |
| `crates/cytoplex-plan` | Logical plan, optimizer, `explain`, `estimate` |
| `crates/cytoplex-exec` | Streaming CPU executor, SIMD kernels |
| `crates/cytoplex-algo` | QC, HVG, PCA, kNN, clustering, DE |
| `crates/cytoplex-gpu` | CubeCL kernels, cudarc bindings |
| `crates/cytoplex-py` | PyO3 bindings only. Thin: convert, call core, return. |
| `python/cytoplex` | Python package and `.pyi` stubs |
| `tests/` | pytest (API, parity, property tests) and fixtures |
| `benchmarks/` | `suite/` (10.3): the benchmark suite vs scanpy and rapids-singlecell, per step, time and peak RSS, with a baseline regression check; `scanpy_workflow/` (10.8): the per-step scripts it runs |
| `docs/` | docs site sources (10.5, `zensical.toml`): `format.md` store format spec (2.1), migration pages, guides; `errors.md` generated from `errors.toml`; home page `index.md` hand-written; design rules and API reference generated into `target/docs-src` by `scripts/docs_hooks.py` before the build |
| `errors.toml` | the error registry (codes, classes, templates, hints, docs links) |
| `llms.txt`, `llms-full.txt` | the public API for agents: signatures, summaries, examples (generated from the stubs, 8.6) |
| `scripts/` | repo tooling, such as `agents_commands.py` (runs the Commands below) |
| `memory/` | lessons learned (indexed) |
| `.github/workflows/` | CI (`ci.yml`), benchmarks (`benchmarks.yml`), the release (`release.yml`, 10.6: `docs/release.md` has the checklist) |
| `.claude/agents/` | sub agent definitions (`bug-hunter`) |
| `deviations.md` | every deviation from scanpy or anndata |
| `INDEX.md` | map of the repo and where the work stands, for an agent taking over |

Pipeline:

```
Python chain of methods
  -> logical plan (typed, names resolved, validated, no data read)
  -> optimizer (pushdown, fusion, sub-plan reuse)
  -> physical plan (device, block sizes, passes)
  -> streaming executor over CellBlocks (CPU or GPU)
  -> terminal: Polars | NumPy | SciPy | DLPack | Zarr store | h5ad
```

**Extension points are small, well-named units.** Adding a plan node, kernel or
algorithm should be one new file plus a registration and tests. If adding a feature
requires editing many unrelated files, the foundation is wrong: stop and tell the user.

## Agent-friendliness

- Every module starts with a short doc comment: what it does, what it does not.
- Small files, one concept each. No hidden global state (R7).
- An agent must be able to inspect a dataset and a plan without reading the matrix:
  `schema()`, `peek()`, `names()`, `estimate()`, `explain()`.
- One command runs everything (lint, type check, cargo test, pytest), and `--only` runs
  the part a change needs. Keep it fast and green.
- **One Rust integration-test binary per crate.** Integration tests live in
  `crates/<crate>/tests/it/`, each file a module of `tests/it/main.rs`. A new test file
  is a new `mod` line there, never a new `tests/<name>.rs`: every such file is another
  binary that links HDF5, Polars and cytoplex again (200 MB or more each). Shared helpers are
  modules of the same binary (`support.rs`, `backends.rs`). Filter by module path
  (`cargo test -p cytoplex-exec --test it -- pca_parity::`); a test that re-runs its own
  binary passes the full path (`store_writer_kill::child_writes_until_killed`). The
  exception is a test that needs the process to itself (a counting or peak-tracking
  `#[global_allocator]`, or a check of the process's memory): it stays a separate
  `tests/<name>.rs` (cytoplex-exec's `cell_block_stream`, `estimate_fixtures`,
  `memory_limit`), and goes into the filter in `.config/nextest.toml`, so the full
  check's nextest run gives it the machine alone, as `cargo test` did (1.7).
  So do cytoplex-store's tests that start other programs (`tests/child_programs/`, no
  filter needed): on Windows a child inherits the HDF5 files open beside it, which then
  cannot be renamed.
- Snapshot and reference files live next to the tests that own them. Update them
  only on purpose, and say so in the commit message.

## Cost discipline

Tokens and the user's computer are a budget. Every agent uses the least of both that
still gives correct work (decided by the user, Dec 14, 2026). Quality comes from a test
that fails without the fix and from reading the diff, not from running everything again.

- **One heavy thing at a time.** One build, test run or measurement on the machine, under
  `nice -n 10`. Look for another session's first. No extra copies of the build folder.
- **Run a check once.** Repeat only what failed or what a later edit could have broken.
- **Measure only what the decision needs:** one before and after on one dataset, no sweeps
  unless the user asks.
- **Short messages.** Briefs and reports between sessions say what changed, what was
  checked and what was not.

- **End the session at the end of a task.** After the task is committed to `main`, pushed, and
  the plan is ticked, stop. Tell the user the task is done and the next one should start in a
  fresh session.
- **Read narrowly.** Search before reading. Read the line range you need, not whole
  files. Do not re-read a file you just edited.
- **Test narrowly while iterating.** Run targeted tests (`cargo test -q -p <crate>
  <name>`, `pytest -q -k <name>`) while working, then the
  task checks once before the commit. Not the full check.
- **Keep output short.** Pipe long command output through `tail` or `grep`. Never dump
  full matrices, plan JSON or benchmark logs into the context. Inspect slices.
- **Cheap sub agents for cheap work.** Searches and mechanical checks go to sub agents
  on a cheaper model. Do not spawn a sub agent for something a few tool calls settle.
- **No open-ended loops.** Before a performance or polish task, ask the user for a
  stop condition (a target number or a time box). If a fix fails twice the same way,
  stop and ask instead of trying a third variant.

## Workflow per task

1. Read the plan, pick an unblocked unticked task. Read relevant `memory/` entries.
2. Look at how the reference does it (scanpy, anndata, and for storage and planning,
   Polars and Zarr). Note the parameters and edge cases you must match.
3. Implement minimally. Write unit tests (Rust) and
   integration and parity tests (Python).
4. Run the task's **Done when** check. Compare with scanpy on the fixtures. If the
   reference looks wrong, follow "Parity with scanpy" above (note, check, ask).
5. Read your own diff for bugs. Start one bug-hunter, once, only for a change that could
   silently give wrong results or damage a store. Fix confirmed bugs surgically.
6. Benchmark if the task touches a hot path (time and peak memory).
7. Format, run the task checks, tick the task and move it to the Done file, commit to `main` with the
   task ID, and push (`git push origin main`).

## Commands

This is the single list of commands. The full check and CI both run the `Run by CI`
block below line by line (`scripts/agents_commands.py`; in CI, the lint job) and fail if any command fails or leaves the
git working tree changed. Change a command here and CI follows; never copy one into
`.github/workflows/ci.yml` by hand. Run from the repo root.

### Run by CI

```bash
uv sync --reinstall-package cytoplex          # dev env, and the extension rebuilt through cargo's incremental build (~2 s when current; never mix in `maturin develop`)
uv run cargo build --workspace --locked   # build all crates (uv run: PyO3 sees .venv python)
uv run python scripts/rust_tests.py --workspace --locked   # Rust tests: cargo-nextest if installed, then the doctests (else cargo test); proptests with a fixed seed (Linux: libpython on LD_LIBRARY_PATH, see below)
uv run python scripts/remote_store_tests.py   # tile reader suite on S3 in MinIO: needs `minio` on PATH (prints SKIPPED without it)
uv run cargo clippy --workspace --all-targets --locked -- -D warnings   # Rust lint
export RUSTC_WORKSPACE_WRAPPER=clippy-driver CLIPPY_ARGS=-D__CLIPPY_HACKERY__warnings__CLIPPY_HACKERY__; uv run cargo test -p cytoplex-gpu --all-targets --all-features --locked && uv run cargo test -p cytoplex-gpu --doc --all-features --locked   # 9.1: lint the GPU features (wgpu, cuda; off in the workspace build) and run the device probe with them (finds none without a GPU), one build: clippy-driver compiles the tests, as `cargo clippy -- -D warnings` would lint them (1.7)
cargo fmt --all                           # Rust format
uv run ruff check --fix && uv run ruff format   # Python lint (import sorting on) and format
uv run pyright                            # Python type check (strict, set in pyproject.toml)
uv run python scripts/error_registry.py --check   # errors.toml: generated code in sync, no unregistered error (R10)
uv run python scripts/stubs.py --check    # python/cytoplex/_cytoplex.pyi is what the bindings generate (R12; drop --check to regenerate)
uv run python scripts/llms_txt.py --check  # llms.txt and llms-full.txt are what the stubs say (8.6; drop --check to regenerate)
uv run --isolated --no-project --python 3.13 --with "zensical>=0.0.74" --with "mkdocstrings-python>=2" --with ruff sh -c "python scripts/docs_hooks.py && zensical build --strict"   # 10.5: the docs site builds with zero warnings (into target/site, nothing deployed)
uv run pytest                             # Python tests (API, parity, hypothesis properties with a fixed seed)
uv run pytest tests/fixtures              # build fixtures (pbmc3k downloads once to .cache/), check digests
uv run python benchmarks/suite/suite.py --smoke   # 10.3, #78: every benchmarked step on small data gives the other tools' results (~1 min)
uv run pre-commit install                 # run the hooks on every git commit (once)
uv run pre-commit run --all-files         # fmt, clippy, ruff, pyright, before every commit
```

### Task checks

What runs before a commit, once (decided by the user, Dec 14, 2026; replaces the full
list before every commit, task 1.7):

- the build, and lint and format for the languages touched;
- the tests of the files touched and of what calls them directly
  (`cargo test -p <crate> --test it -- <module>::`, `pytest -q <file>`);
- the generated-file checks if the public API, a docstring or `errors.toml` changed.

`--only` takes texts that the commands contain (their comments left out) and runs every
command containing one of them, in the listed order:

```bash
uv run --no-project python scripts/agents_commands.py --only "uv sync" "cargo build" error_registry.py stubs.py llms_txt.py
```

A change to documentation or comments alone needs only the commit hooks. After a rebase
onto `main`, rebuild and rerun the task's own tests only if `main` changed code. Say in the
report what was not run; the full check finds the rest before a release.

### Run the whole list

The full check, and what CI does. It takes about 17 minutes of the whole machine, so it
runs only when the user asks, and once before a release (`--list` only prints the commands):

```bash
uv run --no-project python scripts/agents_commands.py --list
uv run --no-project python scripts/agents_commands.py
```

The Rust tests run through cargo-nextest when it is installed (once per machine:
`cargo install cargo-nextest --locked`); without it `scripts/rust_tests.py` runs
`cargo test`, which runs the same tests, only slower.

### On purpose only (not run by CI)

```bash
uv build --wheel -o target/floors && uv run --no-project python scripts/floor_tests.py target/floors/*.whl   # issue 71: the lowest numpy, polars and scipy of pyproject.toml, in an environment of its own (~1 min after the build; CI runs it in its own job, `floors`)
uv run --directory tests python -m fixtures.make_reference   # regenerate scanpy references
uv run cargo test --release -p cytoplex-exec --test it -- thread_scaling:: --ignored --nocapture   # 5.2 thread scaling on pbmc3k (timings)
uv run cargo bench -p cytoplex-exec --bench kernels   # 5.3 SIMD kernel benches (criterion, timings)
uv run python benchmarks/suite/suite.py   # 10.3 benchmark suite vs scanpy (pbmc3k, 10k; --all: every size, step and data shape): table + baseline check, exit 1 on a regression
uv run cargo test --release -p cytoplex-exec --test it -- kernels:: --ignored --nocapture   # 5.3 log1p over every f32 (~2.5 min)
uv run cargo test -p cytoplex-gpu --features wgpu -- --ignored   # 9.1: the probe finds Metal (on an Apple GPU; CI's macOS runners have none)
uv run cargo test -p cytoplex-exec --features wgpu --test it -- gpu_kernels:: --nocapture   # 9.2: each GPU kernel and normalize_total + log1p on pbmc3k vs the CPU, 1e-6 relative, with a timing (prints SKIPPED without a GPU; `--features cuda` for CUDA)
uv run cargo test -p cytoplex-exec --features wgpu --test it -- gpu_matrix:: --nocapture   # 9.8: pca on the GPU vs the CPU (6.5 tolerances) and exact neighbours equal to the CPU, on pbmc3k, with timings (prints SKIPPED without a GPU; `--features cuda` for CUDA)
CYTOPLEX_PROPERTY_SCALE=20 CYTOPLEX_PROPERTY_SEED=7 uv run cargo test --workspace   # 10.1 long proptest run: 20x the cases, other seed
CYTOPLEX_PROPERTY_SCALE=20 CYTOPLEX_PROPERTY_SEED=7 uv run pytest tests/test_properties.py tests/test_stress_*.py   # 10.1 and issue 77: long hypothesis run (about 20 min with TMPDIR and --basetemp on a RAM disk, hours on a disk: every store is synced)
CYTOPLEX_LARGE_CELLS=1500000 uv run pytest tests/test_stress_pressure.py -k large_run -rP   # issue 77: memory_limit of 1, 2 and 4 GB on 300 million entries (a few GB of disk, removed at the end; about 6 min)
CYTOPLEX_SMALL_DISK=/path/on/a/small/volume uv run pytest tests/test_stress_pressure.py -k full_disk   # issue 77: writes to a disk that is really full (an empty volume of at most 1 GB, such as a RAM disk)
```

- **Property tests (10.1):** every proptest takes its configuration from
  `tests/property_cases.rs` (`crate::property_cases::config(cases)`: fixed seed, no
  failure file) and the hypothesis suite is `tests/test_properties.py`; both read
  `CYTOPLEX_PROPERTY_SCALE` (multiplies the cases) and `CYTOPLEX_PROPERTY_SEED` (draws other
  cases). A new proptest uses `config`, never `ProptestConfig` directly; a new hypothesis
  test uses `property_cases` of `tests/property_settings.py`, never `settings`.
- **Stress tests (issue 77):** `tests/test_stress_*.py` run on generated matrices
  (`tests/parity/generated.py`): `scanpy` (every step compared with scanpy), `inputs`
  (awkward shapes, values, names and dtypes), `round_trips` (import, export, `concat`),
  `equivalences` (the same answer by another way) and `pressure` (cancelled, killed and
  failing writes, damaged and replaced stores, several processes, memory limits). A failure
  becomes a small fixed regression test. An `xfail(strict=True)` there is a known fault that
  waits for a decision: take it off with the fix.

- **Bench:** the suite (10.3, `benchmarks/suite/README.md`) runs 10.8's per-step scripts
  against scanpy (and rapids-singlecell where CUDA exists) plus 5.3's criterion kernel
  bench, writes a Markdown table and compares cytoplex's numbers with
  `benchmarks/suite/baseline-<platform>.json` (exit 1 past the thresholds stated there).
  The full check runs only its `--smoke` mode; the full suite runs by hand or with
  `gh workflow run benchmarks.yml`. The darwin-arm64 baseline is provisional until 12.1.
- **Linux:** the Rust test binary links libpython, so `cargo test` needs it on the
  loader path once per shell:
  `export LD_LIBRARY_PATH="$(uv run python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"`.

## Memory index

See [memory/README.md](memory/README.md). Always read it before starting work.
