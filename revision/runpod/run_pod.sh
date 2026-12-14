#!/usr/bin/env bash
# Start this pod's share of the work in the background (survives closing SSH). Examples:
#   bash run_pod.sh original 2870320330 3702237268     # original KAPALM, these seeds
#   bash run_pod.sh impact 2870320330                  # noise_p50, noise_p100, filtered, legacy for one seed
#   bash run_pod.sh ablation 2870320330                # w/o graph pooling, w/o interaction node
#   bash run_pod.sh fewshot_original 2870320330        # original KAPALM few-shot (all k) for one seed
# JOBS=2 bash run_pod.sh ...  runs two trainings at once on this GPU (only if the benchmark shows spare capacity).
# Progress: tail -f /workspace/pod_logs/$(hostname).log ; finished runs land in /workspace/kapalm/revision/results/runs
set -euo pipefail
source "$(dirname "$0")/env.sh"
# DataLoader workers pass each batch back as file descriptors; the default soft limit (1024) is too low
ulimit -n "$(ulimit -Hn)" 2>/dev/null || ulimit -n 65536
# RUNPOD_POD_ID / RUNPOD_API_KEY (pod-scoped) reach only the container's main process, not SSH shells
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed -E "s/^([^=]*)=(.*)$/export \\1='\\2'/")"
stage=$1; shift   # one stage, or several joined with '+' (e.g. impact+ablation), all on the same seeds
seeds="$*"
for st in ${stage//+/ }; do
  case $st in
    original) export ORIGINAL_SEEDS="$seeds" ;;
    impact|ablation) export IMPACT_SEEDS="$seeds" ;;
    main|fewshot|fewshot_original|fewshot_ours) [[ -n "$seeds" ]] && export SEEDS="$seeds" ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
done
mkdir -p "$VOL/pod_logs"
cd "$REPO"
# AUTOSTOP=0 keeps the pod running afterwards; by default it stops itself (no idle GPU billing)
nohup bash -c 'bash revision/run_all.sh ${1//+/ }; echo "[$(date +%H:%M:%S)] run_all exit $?"
  if [[ ${AUTOSTOP:-1} == 1 && -n ${RUNPOD_POD_ID:-} ]]; then echo "stopping pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"; fi' \
  _ "$stage" >> "$VOL/pod_logs/$(hostname).log" 2>&1 < /dev/null &
disown
echo "started $stage [$seeds] -> $VOL/pod_logs/$(hostname).log"
