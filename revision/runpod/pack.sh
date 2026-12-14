#!/usr/bin/env bash
# Build the RunPod upload bundle on the Mac (no .env, no API keys):
#   bash revision/runpod/pack.sh            code + dataset + main graph tensors (enough for original KAPALM and ours)
#   bash revision/runpod/pack.sh variants   graph tensors of the link-noise / filtered / legacy experiments
# Output: ../work/runpod_bundle/
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=../work/runpod_bundle
mkdir -p "$OUT"
if [[ ${1:-} == variants ]]; then
  files=(noise_p50_top20_first_degree.pt noise_p100_top20_first_degree.pt filtered_top20_first_degree.pt main_top20_legacy.pt)
  for f in "${files[@]}"; do [[ -f ../work/graph_tensors/$f ]] || { echo "missing $f (still building?)"; exit 1; }; done
  COPYFILE_DISABLE=1 tar -cf "$OUT/graph_tensors_variants.tar" -C ../work $(printf 'graph_tensors/%s ' "${files[@]}")
else
  COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='.DS_Store' --exclude='revision/results/runs' \
      -czf "$OUT/code.tar.gz" revision requirements.txt
  cp "../indomalay_remove_dibawah 10 kata dihapus_56k.xlsx - Sheet1.csv" "$OUT/dataset.csv"
  COPYFILE_DISABLE=1 tar -cf "$OUT/graph_tensors.tar" -C ../work \
      graph_tensors/main_topall_first_degree.pt graph_tensors/main_top20_first_degree.pt
fi
ls -lh "$OUT"
