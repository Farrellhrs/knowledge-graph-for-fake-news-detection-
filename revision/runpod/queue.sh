#!/usr/bin/env bash
# Run several stages one after another in the background, then stop this pod. Each item is "stage[+stage] [seeds...]":
#   bash queue.sh "original 4128769719 2094899680" "fewshot_original"
#   WAIT_PID=1234 bash queue.sh ...   # first wait for an already-running job (PID) to finish
#   AUTOSTOP=0 bash queue.sh ...      # keep the pod running afterwards
# Progress: tail -f /workspace/pod_logs/$(hostname).log
set -euo pipefail
source "$(dirname "$0")/env.sh"
ulimit -n "$(ulimit -Hn)" 2>/dev/null || ulimit -n 65536
# RUNPOD_POD_ID / RUNPOD_API_KEY (pod-scoped) reach only the container's main process, not SSH shells
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed -E "s/^([^=]*)=(.*)$/export \1='\2'/")"
mkdir -p "$VOL/pod_logs"
cd "$REPO"
log="$VOL/pod_logs/$(hostname).log"
nohup bash -c '
  if [[ -n ${WAIT_PID:-} ]]; then echo "[$(date +%H:%M:%S)] queue waiting for PID $WAIT_PID"; while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done; fi
  for item in "$@"; do
    read -r stage seeds <<< "$item"
    data=indomalay  # "stage@politifact" / "stage@gossipcop" selects an English dataset
    if [[ $stage == *@* ]]; then data=${stage#*@}; stage=${stage%@*}; fi
    echo "[$(date +%H:%M:%S)] queue item: $stage@$data [${seeds:-default seeds}]"
    (
      export KAPALM_DATA=$data
      unset KAPALM_DATASET; source revision/runpod/env.sh
      for st in ${stage//+/ }; do
        case $st in
          original) export ORIGINAL_SEEDS="$seeds" ;;
          impact|ablation) [[ -n "$seeds" ]] && export IMPACT_SEEDS="$seeds" ;;
          main|textonly|fewshot|fewshot_original|fewshot_ours) [[ -n "$seeds" ]] && export SEEDS="$seeds" ;;
          *) echo "unknown stage $st"; exit 1 ;;
        esac
      done
      bash revision/run_all.sh ${stage//+/ }
    ); echo "[$(date +%H:%M:%S)] queue item exit $?: $stage"
  done
  echo "[$(date +%H:%M:%S)] queue finished"
  if [[ ${AUTOSTOP:-1} == 1 && -n ${RUNPOD_POD_ID:-} ]]; then echo "stopping pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"; fi
' _ "$@" >> "$log" 2>&1 < /dev/null &
disown
echo "queued $# item(s) -> $log"
