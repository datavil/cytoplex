# Tests ported from scanpy and anndata

Some tests of this folder's parent are ports of tests of two projects, rewritten for
cytoplex's API. Each says where it comes from (project, version, file, test) in its
docstring. They live in `tests/test_upstream_scanpy.py` and
`tests/test_upstream_anndata.py`, and read the files stored here.

| Project | Version | Commit | Source |
| --- | --- | --- | --- |
| scanpy | 1.12.5 | `02513e1ac31a7e8fb4b0349ff9039cc66812f40c` | <https://github.com/scverse/scanpy> |
| anndata | 0.13.4 | `a487b81d38d4bfe7c7d76f01eed72a8622665c65` | <https://github.com/scverse/anndata> |

When the pinned version of either project changes, compare the named tests between the
two versions and port what changed.

## Stored files

Unchanged copies, so that the tests work offline (`tests/test_upstream_files.py` checks
them against this table).

| File | Origin | Used by | SHA-256 |
| --- | --- | --- | --- |
| `scanpy/seurat_hvg.csv` | scanpy 1.12.5, `tests/_scripts/seurat_hvg.csv` | `test_compare_to_upstream` | `4bfdd04a9b07671b16312df7bbaa98dae0cbe586bdf0161810c7f74f40df2a93` |
| `scanpy/cell_ranger_hvg.csv` | scanpy 1.12.5, `tests/_scripts/cell_ranger_hvg.csv` | `test_compare_to_upstream` | `c0788e85060ab158e9d28d3955562e26256972594890cab7849de59838a9c150` |
| `scanpy/seurat_hvg_v3.csv.gz` | scanpy 1.12.5, `tests/_scripts/seurat_hvg_v3.csv.gz` | `test_compare_to_seurat_v3` | `0c70686ea5e0a013b184a24b391d0d434d3373584d85704a0f263af846ba397f` |
| `scanpy/objs-t-test.npz` | scanpy 1.12.5, `tests/_data/objs-t-test.npz` | `test_results` | `6e4a64d3f593f13736913caebbd91a911eee690b30b20c10cc6a3f25a67600b8` |
| `scanpy/objs-wilcoxon.npz` | scanpy 1.12.5, `tests/_data/objs-wilcoxon.npz` | `test_results` | `be13b9790f06c8845fb03a8e6fcc796523426db1c4802a2858e4902e757b3c1c` |
| `anndata/v0.7.8/adata.h5ad` | anndata 0.13.4, `tests/data/archives/v0.7.8/adata.h5ad` | `test_backwards_compat_files_before_0_8` | `bf1fb26ad83c648fa178f3c02b77aa2cb779d594a6d2f66d084e1812d44270da` |
| `anndata/v0.11.4/adata.h5ad` | anndata 0.13.4, `tests/data/archives/v0.11.4/adata.h5ad` | `test_backwards_compat_files` | `b0c6baf3fcb946a9dfbd9432481e6fbff76253a02c6286bf1704147b6b77f229` |
| `anndata/v0.13.3/adata.h5ad` | anndata 0.13.4, `tests/data/archives/v0.13.3/adata.h5ad` | `test_backwards_compat_files` | `cd69f789858aa470ea1e6d7ac838b4de661b5dc7e4f8257fc86d95530995463f` |

The tables hold what R's Seurat and Cell Ranger's R kit computed (`seurat_extract_hvg.r`
and `seurat_extract_hvg_v3.r` beside them in scanpy); the `.h5ad` files hold random
values, written by the anndata version in their path.

## Licences

The ported tests and the stored files are covered by the licences below, not by
cytoplex's own. Nothing here is part of the published packages.

No 10x Genomics sample file is copied, although scanpy's tests use some: scanpy does not
say which 10x dataset they come from, so their terms of use could not be established. The
tests build small files of the same layout instead.

### scanpy

```text
BSD 3-Clause License

Copyright (c) 2025 scverse®
Copyright (c) 2017 F. Alexander Wolf, P. Angerer, Theis Lab
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### anndata

```text
BSD 3-Clause License

Copyright (c) 2025, scverse®
Copyright (c) 2017-2018, P. Angerer, F. Alexander Wolf, Theis Lab
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
