# Executor threads: one rayon pool per run, `install`, timing tests in release (task 5.2)

**Works:** `cytoplex_exec::BlockStream` builds a `rayon::ThreadPool` of exactly
`ExecuteOptions::threads` (R7: no global pool size) and runs the producer on a thread
of its own, each window inside `pool.install(|| ...)` (since 5.20: the whole run was
one `install` before). Everything rayon below it (the tile
reader's `par_iter` over tiles and blocks, zarrs' codec concurrency, the operators'
`into_par_iter` over blocks) then runs on that pool, so the thread count holds end to end.
An indexed parallel collect (`Vec::into_par_iter().map().collect::<Vec<_>>()`) keeps
cell order on any thread count (R11). A rendezvous `sync_channel(0)` gives
backpressure with at most `blocks_in_flight + 1` blocks held; Drop drops the receiver
before joining, so a producer blocked in `send` gets an error and returns.

**Watch out:**
- Each block carries every layer the scan read; drop what the output does not read,
  or projected-away layers ride along (a test caught it). Since 5.16 a layer goes back
  to the pool right after its last reader (`operator::kept_layers`, also between the maps
  of a fused pass, so `log1p` reuses `counts`' buffers). It barely moves the workflow's
  peak: a handle terminal's output reads every layer, and the peak is the first pass's
  RSS growth (5.18) and the output's last stream. The estimate counts a block's largest
  step and its most buffers at once, not the sum of every layer written.
- Thread scaling is a timing check: keep it `#[ignore]` and run it in release
  (`uv run cargo test --release -p cytoplex-exec --test it -- thread_scaling::
  --ignored --nocapture`), with a warm-up run and the median of several. On this 10-core Mac
  (4 performance + 6 efficiency cores) pbmc3k at 128 x 4096 tiles gave 1.84x, 2.74x,
  4.09x at 2, 4, 8 threads with as many blocks in flight; past 4 threads the
  efficiency cores add less.
- Since 5.13 a run holds one block in flight per thread (`PhysicalOptions::for_threads`;
  `explain`/`estimate` take `threads=`, default as 2). On the 50k data, 10 threads went
  from 2.5x to 3.6x (preprocessing) but peak memory doubled. 5.14 won it back: on more
  than 2 threads blocks hold `ceil(2C / threads)` cells, **cut from whole reads** by the
  reader (`cell_blocks_in_parts`: tiles decoded once, parts joined in parallel). Reading
  each small part from the store (5.5's split reads) cost 10% (5x tile reads, chunks
  decoded twice); copying parts out of a block joined on one thread cost 6% (2 of 10
  threads joining). Past ~3.6x the cap here is the hardware: CPU time
  grows 1.7x from 1 to 10 threads (efficiency cores, shared bandwidth), not block count.
  Under a limit the fit tries the threads, then powers of two below (not halvings).
- **The caller's own parallel work goes on the run's pool too (5.20).** Rayon work started
  outside any pool (`par_iter`, `rayon::join`, zarrs' codec concurrency) runs on rayon's
  *global* pool, one thread per core, whatever `threads` is. The sink's writes did that
  until 5.20; they now `install` on `BlockStream::thread_pool()`. **Never `install` while
  the producer holds a pool thread waiting to send:** with one thread the caller's job
  waits behind a worker blocked in a channel `send`, a deadlock. That is why the producer
  `install`s per window and sends outside the pool, and why the sink reads its stream
  outside `install` (only `push`, `create` and the tail after the stream ends go in).
  Check: `tests/sink_threads.rs` holds every global-pool thread with a waiting job, so any
  work that leaks there hangs (a deadline fails the test). Polars' own pool (`POOL`, Parquet
  table I/O) is not rayon's global pool and is not covered.
