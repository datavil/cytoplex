"""cytoplex's whole workflow from the store, written as .h5ad, in one process (end-to-end arm)."""

import sys
from pathlib import Path

sys.path.insert(0, "/Volumes/ZKT7/LIFE/dev/datavil/cytoplex/benchmarks/scanpy_workflow")
store, out, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.argv = [sys.argv[0], "--with-umap"]
from cytoplex_breakdown import build_prefixes

Path(out).unlink(missing_ok=True)
build_prefixes(store, "exact")["umap"].sink_h5ad(out, threads=threads)
