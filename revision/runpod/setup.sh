#!/usr/bin/env bash
# One-time setup of a pod (run on every pod; the first one also builds the shared text-feature cache).
#   bash /workspace/kapalm/revision/runpod/setup.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO"
echo "== GPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== Python packages"
# transformers 4.57 refuses torch < 2.6 for .bin checkpoints; cu124 wheels also run on the CUDA 12.4 hosts
$PYTHON -c "import torch,sys; sys.exit(0 if tuple(map(int, torch.__version__.split('+')[0].split('.')[:2])) >= (2, 6) else 1)" ||
  $PYTHON -m pip install -q "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
# the image's torchvision/torchaudio are built for its old torch and break `from transformers import BertModel`
$PYTHON -m pip uninstall -y -q torchvision torchaudio 2>/dev/null || true
$PYTHON -m pip install -q "torch_geometric==2.8.0.post1" "transformers==4.57.6" networkx pandas numpy scipy \
    scikit-learn tqdm pyarrow
$PYTHON -c "import torch, torch_geometric, transformers; assert torch.cuda.is_available(); print('torch', torch.__version__, 'pyg', torch_geometric.__version__, 'transformers', transformers.__version__, 'bf16', torch.cuda.is_bf16_supported()); from transformers import BertModel"
free -g | head -2; df -h "$VOL" | tail -1

if [[ ${KAPALM_DATA:-indomalay} != indomalay ]]; then
  # English dataset: bundle/<name>_work.tar holds <name>/text_features (+ <name>/graph_tensors once the KG is built)
  W=$($PYTHON -c "from revision.config import WORK_DIR; print(WORK_DIR)")
  mkdir -p "$KAPALM_WORK"
  for t in "$VOL"/bundle/${KAPALM_DATA}_*.tar; do if [[ -f $t ]]; then tar -xf "$t" -C "$KAPALM_WORK"; fi; done
  ls -lh "$W/graph_tensors" 2>/dev/null || true
  FEAT=$($PYTHON -c "from revision.training.precompute_features import feature_paths; print(feature_paths()[0])")
  [[ -f $FEAT/meta.json ]] || $PYTHON -m revision.training.precompute_features
  echo "== setup done ($KAPALM_DATA)"; exit 0
fi
echo "== graph tensors -> $KAPALM_WORK"
mkdir -p "$KAPALM_WORK"
[[ -f $KAPALM_WORK/graph_tensors/main_topall_first_degree.pt ]] || tar -xf "$VOL/bundle/graph_tensors.tar" -C "$KAPALM_WORK"
# link-experiment variants, once uploaded (re-run setup.sh, or just this line, after uploading them)
[[ -f $VOL/bundle/graph_tensors_variants.tar && ! -f $KAPALM_WORK/graph_tensors/main_top20_legacy.pt ]] &&
  tar -xf "$VOL/bundle/graph_tensors_variants.tar" -C "$KAPALM_WORK"
ls -lh "$KAPALM_WORK/graph_tensors"

echo "== text features"
FEAT=$($PYTHON -c "from revision.training.precompute_features import feature_paths; print(feature_paths()[0].name)")
SHARED=$VOL/fwork/text_features
if [[ -f $SHARED/$FEAT/meta.json ]]; then
  echo "copying the shared cache to local disk"
  mkdir -p "$KAPALM_WORK/text_features/$FEAT"
  cp "$SHARED/$FEAT/hidden.f16" "$KAPALM_WORK/text_features/$FEAT/"
  cp "$SHARED/$FEAT/meta.json" "$KAPALM_WORK/text_features/$FEAT/"
else
  if [[ -f $KAPALM_WORK/text_features/$FEAT/meta.json ]]; then echo "already computed on this pod"
  else
    echo "computing text features on this pod (~20-40 min)"
    $PYTHON -m revision.training.precompute_features
  fi
  if [[ ${SHARE_FEATURES:-0} == 1 ]]; then   # only useful with a network volume shared by several pods
    mkdir -p "$SHARED/$FEAT"
    cp "$KAPALM_WORK/text_features/$FEAT/hidden.f16" "$SHARED/$FEAT/"
    cp "$KAPALM_WORK/text_features/$FEAT/meta.json" "$SHARED/$FEAT/"   # meta.json last = cache complete
  fi
fi
echo "== setup done"
