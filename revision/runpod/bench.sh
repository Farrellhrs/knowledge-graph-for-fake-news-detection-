#!/usr/bin/env bash
# Time one training epoch of original KAPALM and of ours on this GPU (results are deleted afterwards).
#   bash /workspace/kapalm/revision/runpod/bench.sh [num_workers]
set -uo pipefail
source "$(dirname "$0")/env.sh"
# DataLoader workers pass each batch back as file descriptors; the default soft limit (1024) is too low
ulimit -n "$(ulimit -Hn)" 2>/dev/null || ulimit -n 65536
cd "$REPO"
W=${1:-4}
for m in original ours; do
  $PYTHON -m revision.training.train --model $m --seed 2870320330 --epochs 1 --num-workers "$W" \
      --run-name "bench_${m}_w$W" 2>&1 | grep -aE "epoch |large graphs|Error|error" | tail -n 3
  $PYTHON - "$m" "$W" <<'PY'
import json, sys
from revision import config as C
m, w = sys.argv[1], sys.argv[2]
r = json.load(open(C.RESULTS_DIR / "runs" / f"bench_{m}_w{w}" / "results.json"))
print(f"BENCH {m} workers={w}: epoch {r['mean_epoch_time_sec']:.0f}s  "
      f"(Mac: {'1093' if m == 'original' else '200'}s)  peak GPU mem {r['peak_gpu_memory_gb']:.1f} GB")
PY
  rm -rf "revision/results/runs/bench_${m}_w$W" "$KAPALM_WORK/runs/bench_${m}_w$W"
done
free -g | head -2
