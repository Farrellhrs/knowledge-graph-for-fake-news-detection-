# Sourced by the RunPod scripts. Layout (Community Cloud pods have no network volume, so each pod has its own
# persistent /workspace disk, which survives stop/start; only the container disk is wiped):
#   /workspace/kapalm  code + results     /workspace/bundle  uploaded data
#   /workspace/work    graph tensors, text features, checkpoints, logs
export VOL=${VOL:-/workspace}
export KAPALM_WORK=${KAPALM_WORK:-$VOL/work}
# KAPALM_DATA=politifact|gossipcop selects an English dataset (bundle/<name>_01.csv); default is the 56k corpus
if [[ ${KAPALM_DATA:-indomalay} == indomalay ]]; then
  export KAPALM_DATASET=${KAPALM_DATASET:-$VOL/bundle/dataset.csv}
else
  export KAPALM_DATASET=${KAPALM_DATASET:-$VOL/bundle/${KAPALM_DATA}_01.csv}
fi
export PYTHON=${PYTHON:-python}
export REPO=$VOL/kapalm
