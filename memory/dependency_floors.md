# Old numpy, polars and scipy (issue #71)

`scripts/floor_tests.py WHEEL` installs the floors of `pyproject.toml` in an environment of
its own and runs the tests of what crosses into the three packages. `--set polars=1.31.0`
tries another version. Lower or raise a floor only with it.

**What each older version lacks** (tried on Python 3.11 and 3.12):

| Version | What happens | What cytoplex does |
|---|---|---|
| polars 1.x | An error raised in the iterator of an IO source, as in `pl.defer`, becomes `ComputeError` | `lazy_source.rs` raises in the call that makes the iterator |
| polars < 1.32 | Does not know the Arrow metadata of an `Enum` (`_PL_ENUM_VALUES2`) and gives a `Categorical` | `handoff::to_polars` casts it back |
| polars 1.25 to 1.31 | `collect()` of any IO source gives a `Categorical` where the schema says `Enum` | `lazy_source.rs` adds a cast |
| polars < 1.33 | `register_io_source` has no `is_pure` | Not passed |
| polars < 1.30 | An error in that call becomes `ComputeError` too: coded errors are lost | The floor |
| numpy < 2.4 | Another device in `__dlpack__` is a `ValueError` (`TypeError` before 2.1) | Documented |
| numpy < 2.1 | `__dlpack__` takes only `stream` | The other arguments are left out |

numpy 1.23.2 and scipy 1.9.2 are the first with wheels for Python 3.11, the oldest Python
the test suite runs on. Lower ones exist for 3.10 and were not tried.

**Broke:** `uv pip install --resolution lowest-direct cytoplex.whl` counts the wheel as the
direct requirement, so its dependencies come in their newest versions. Pin the floors beside it.

**Broke:** tests that read a store with `pl.read_parquet` and expect an `Enum`: Python Polars before
1.32 reads the file's `Enum` as a `Categorical`. Read through cytoplex.
