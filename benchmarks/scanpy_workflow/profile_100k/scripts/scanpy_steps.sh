#!/bin/bash
# scanpy per step at 100k: 3 warm runs per thread count, one JSON line each.
D=/Volumes/ZKT7/LIFE/dev/datavil/cytoplex-100k
cd /Volumes/ZKT7/LIFE/dev/datavil/cytoplex/benchmarks/scanpy_workflow || exit 1
: > "$D/scanpy_steps.jsonl"
for t in 1 4 10; do
  for r in 1 2 3; do
    load=$(sysctl -n vm.loadavg | awk '{print $2}')
    line=$(uv run --no-sync python run_scanpy.py "$D/counts.h5ad" "$D/scanpy_out.h5ad" --threads "$t" --warmup 6000 2>>"$D/scanpy_steps.log" | tail -1)
    echo "{\"threads\": $t, \"round\": $r, \"load\": $load, \"run\": $line}" >> "$D/scanpy_steps.jsonl"
  done
done
