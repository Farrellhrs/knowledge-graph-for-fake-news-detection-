#!/usr/bin/env bash
# Upload bundle for the English datasets (no .env, no API keys). Output: ../work/runpod_bundle_en/
#   bash revision/runpod/pack_english.sh features   code + datasets + text features (enough for text_only runs)
#   bash revision/runpod/pack_english.sh graphs     graph tensors of both datasets (after the KG stage)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=../work/runpod_bundle_en
mkdir -p "$OUT"
COPYFILE_DISABLE=1 tar --no-xattrs --exclude='__pycache__' --exclude='.DS_Store' --exclude='revision/results' \
    -czf "$OUT/code.tar.gz" revision requirements.txt
for d in politifact gossipcop; do
  if [[ ${1:-features} == features ]]; then
    cp "dataset/${d}_01.csv" "$OUT/"
    COPYFILE_DISABLE=1 tar -cf "$OUT/${d}_features.tar" -C ../work "$d/text_features"
  else
    COPYFILE_DISABLE=1 tar -cf "$OUT/${d}_graphs.tar" -C ../work "$d/graph_tensors"
  fi
done
ls -lh "$OUT"
