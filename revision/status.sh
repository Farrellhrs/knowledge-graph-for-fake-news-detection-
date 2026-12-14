#!/usr/bin/env bash
# Live status of the revision pipeline (refreshes every 20 s; Ctrl+C only stops the viewer).
#   bash revision/status.sh
LOGS="$(cd "$(dirname "$0")/../.." && pwd)/work/logs"
RUNS="$(cd "$(dirname "$0")" && pwd)/results/runs"
while true; do
  clear
  echo "KAPALM revision pipeline - $(date '+%a %d %b %H:%M:%S')"
  if pgrep -f "revision/run_all.sh" >/dev/null; then echo "pipeline: RUNNING"; else echo "pipeline: NOT RUNNING"; fi
  echo
  echo "--- pipeline (last lines)"
  tail -n 6 "$LOGS/pipeline.log" 2>/dev/null
  echo
  echo "--- knowledge graph stage"
  tail -c 2000 "$LOGS/kg_stage.log" 2>/dev/null | tr '\r' '\n' | grep -v '^\s*$' | tail -n 2
  echo
  echo "--- training runs in progress"
  for pid in $(pgrep -f "revision.training.train"); do
    name=$(ps -o command= -p "$pid" | sed -E 's/.*--model ([a-z_]+).*--seed ([0-9]+).*/\1 seed \2/')
    echo "  $name"
  done
  newest=$(ls -t "$LOGS"/*seed*.log 2>/dev/null | head -n 2)
  for f in $newest; do echo "  $(basename "$f" .log): $(grep -a 'epoch ' "$f" | tail -n 1 | sed -E 's/^\[[^]]*\] //')"; done
  echo
  echo "--- finished runs: $(find "$RUNS" -name results.json 2>/dev/null | wc -l | tr -d ' ')"
  find "$RUNS" -name results.json 2>/dev/null | xargs ls -t 2>/dev/null | head -n 5 | while read -r f; do
    d=$(basename "$(dirname "$f")")
    f1=$(python3 -c "import json,sys; print(round(100*json.load(open(sys.argv[1]))['test_f1'],2))" "$f" 2>/dev/null)
    echo "  $d  test F1 $f1"
  done
  sleep 20
done
