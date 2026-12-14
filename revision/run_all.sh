#!/usr/bin/env bash
# Revision pipeline for IndoMalayHoax-56k: one command from start to finish.
#
#   conda activate kapalm
#   caffeinate -i bash revision/run_all.sh          # everything (stop with Ctrl+C, re-run to continue)
#
# Re-running always continues where it stopped: finished steps/runs are skipped,
# interrupted full-scale runs resume from their last epoch.
#
# Stages (run a subset with e.g. `bash revision/run_all.sh main fewshot`):
#   kg        knowledge graphs + KG error analysis   (replaces preprocess_dataset_improved_indo.py)
#   splits    export splits/seeds for co-authors
#   features  cache frozen IndoBERT layers (~23 GB, once)
#   textonly  text-only baseline runs (need no graphs)
#   main      full-scale: 10 seeds x {ours, text_only}   (replaces full_scale/indomalay)
#   fewshot   k in {2,4,8,16,100}: 10 seeds x {ours, original, text_only} (replaces few_shot/indomalay)
#   impact    link-noise (50%, 100%) / filtered-links / legacy-fine-graph runs (3 seeds, 12 runs)
#   ablation  w/o attentive graph pooling, w/o interaction node (3 seeds, 6 runs)
#   original  full-scale original KAPALM, ORIGINAL_SEEDS (first 5 seeds; ~30 h each on an M5)
#   ft        optional: standard IndoBERT full fine-tuning (skip if a co-author runs it)
#   analyze   significance, KG impact, efficiency and dataset-bias tables
# Default (`all`): kg runs in the background while splits, features and textonly run
# on the GPU; then main, fewshot, impact, ablation, original, analyze.
#
# Parallelism (the old --parallel --workers N), set as env vars or in .env:
#   WORKERS=8          concurrent LLM / Wikidata requests in the kg stage
#   KAPALM_SPARQL_CONCURRENCY=4   parallel SPARQL queries (Wikidata allows max 5)
#   JOBS=1             full-scale training runs in parallel
#   FEWSHOT_JOBS=1     few-shot training runs in parallel (2+ does not fit 24 GB with unpruned KAPALM graphs)
set -uo pipefail
cd "$(dirname "$0")/.."
if [[ -f .env ]]; then  # API keys / settings; variables already exported in the shell win
  while IFS='=' read -r key value; do
    [[ -z "$key" || "$key" == \#* ]] && continue
    key=${key#export }; key=${key// /}
    value=${value%%[[:space:]]#*}                                       # trailing comment
    value=${value#"${value%%[![:space:]]*}"}; value=${value%"${value##*[![:space:]]}"}  # trim
    [[ $value == \"*\" || $value == \'*\' ]] && value=${value:1:${#value}-2}       # quotes
    [[ -n "$value" && -z "${!key:-}" ]] && export "$key=$value"
  done < .env
fi
PY=${PYTHON:-python}
WORKERS=${WORKERS:-8}
JOBS=${JOBS:-1}
FEWSHOT_JOBS=${FEWSHOT_JOBS:-1}
export KAPALM_SPARQL_CONCURRENCY=${KAPALM_SPARQL_CONCURRENCY:-4}
SEEDS=${SEEDS:-$($PY -c "from revision.config import SEEDS; print(*SEEDS)")}
IMPACT_SEEDS=${IMPACT_SEEDS:-$($PY -c "from revision.config import IMPACT_SEEDS; print(*IMPACT_SEEDS)")}
# Full-scale original KAPALM (unpruned graphs) takes ~30 h per seed on a 24 GB M5, so it runs last and on
# the first 5 shared seeds (paired with ours by seed). Raise to 10 with ORIGINAL_SEEDS="$SEEDS".
# KAPALM_DATA=politifact/gossipcop (short texts, cheap): all 10 seeds by default.
WORK=$($PY -c "from revision.config import WORK_DIR; print(WORK_DIR)")
ENGLISH=$($PY -c "from revision.config import ENGLISH; print(int(ENGLISH))")
if [[ $ENGLISH == 1 ]]; then ORIGINAL_SEEDS=${ORIGINAL_SEEDS:-$SEEDS}; fi
ORIGINAL_SEEDS=${ORIGINAL_SEEDS:-$(echo $SEEDS | cut -d' ' -f1-5)}
KS=${KS:-"2 4 8 16 100"}
# Link-quality interventions trained in the impact stage (3 seeds each, plus the legacy fine graph).
# Also available from s7: noise_p25 filtered_strict raw_links (raw_links needs extra Wikidata fetching).
IMPACT_VARIANTS=${IMPACT_VARIANTS:-"noise_p50 noise_p100 filtered"}
LOG_DIR=$WORK/logs
RUNS=$($PY -c "from revision.config import RESULTS_DIR; print(RESULTS_DIR)")/runs
mkdir -p "$LOG_DIR"
FAILED=0

say() { echo "[$(date +%H:%M:%S)] $*"; }

step() {  # step <log-name> <command...>: run one pipeline step, logging to $LOG_DIR/<log-name>.log
  local name=$1; shift
  say "==> $name"
  "$@" 2>&1 | tee -a "$LOG_DIR/$name.log"
  return "${PIPESTATUS[0]}"
}

# ---------------------------------------------------------------- KG stage
KG_DONE=$WORK/kg/.kg_stage_done  # delete it to rebuild the KG from the cached steps

stage_kg() {
  if [[ -f "$KG_DONE" ]]; then
    say "KG already built ($KG_DONE); only retrying the LLM judge"
    step s6_judge $PY -m revision.kg_pipeline.s6_link_judge judge --workers "$WORKERS" ||
      say "LLM judge incomplete (see kg_stage.log); training continues, re-run the pipeline later to finish it"
    step s6_score $PY -m revision.kg_pipeline.s6_link_judge score || return 1
    return 0
  fi
  step s1_ner $PY -m revision.kg_pipeline.s1_ner || return 1
  if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    say "OPENAI_API_KEY is not set (add it to .env). KG stage paused after NER; re-run to continue."
    return 2
  fi
  step s2_normalize $PY -m revision.kg_pipeline.s2_normalize --workers "$WORKERS"         || return 1
  step s3_link      $PY -m revision.kg_pipeline.s3_link --workers "$WORKERS"              || return 1
  step s4_fetch     $PY -m revision.kg_pipeline.s4_build_graphs fetch --workers "$WORKERS" || return 1
  step s4_assemble  $PY -m revision.kg_pipeline.s4_build_graphs assemble                  || return 1
  step s5_analysis  $PY -m revision.kg_pipeline.s5_error_analysis                         || return 1
  step s6_sample    $PY -m revision.kg_pipeline.s6_link_judge sample --n 600              || return 1
  # the LLM judge only feeds the error analysis: if it fails (e.g. no API credit), training goes on
  step s6_judge     $PY -m revision.kg_pipeline.s6_link_judge judge --workers "$WORKERS"  ||
    say "LLM judge incomplete (see kg_stage.log); training continues, re-run the pipeline later to finish it"
  step s6_score     $PY -m revision.kg_pipeline.s6_link_judge score                       || return 1
  step s7_variants  $PY -m revision.kg_pipeline.s7_graph_variants $IMPACT_VARIANTS             || return 1
  touch "$KG_DONE"
}

stage_splits()   { step splits   $PY -m revision.export_splits; }
stage_features() { step features $PY -m revision.training.precompute_features; }

# ---------------------------------------------------------- training jobs
# Run names must match train.py's run_name(); a mismatch only costs a quick re-check.
tag() {
  case $1 in
    ours) echo "ours_top20_first_degree_main" ;;
    original) echo "original_first_degree_main" ;;
    text_only) echo "text_only" ;;
  esac
}
job() { printf '%s\t%s\t%s\n' "$1" "$RUNS/$1/results.json" "$2"; }

jobs_main() {  # jobs_main <models...>
  local seed m
  for seed in $SEEDS; do for m in "$@"; do
    job "$(tag "$m")_seed$seed" "$PY -m revision.training.train --model $m --seed $seed"
  done; done
}
jobs_original() {
  local seed
  for seed in $ORIGINAL_SEEDS; do
    job "$(tag original)_seed$seed" "$PY -m revision.training.train --model original --seed $seed"
  done
}
jobs_fewshot() {  # jobs_fewshot <models...>
  local k seed m
  for k in $KS; do for seed in $SEEDS; do for m in "$@"; do
    job "$(tag "$m")_k${k}_seed$seed" "$PY -m revision.training.train --model $m --k-shot $k --seed $seed"
  done; done; done
}
jobs_impact() {
  local seed v
  for seed in $IMPACT_SEEDS; do
    for v in $IMPACT_VARIANTS; do
      job "ours_top20_first_degree_${v}_seed$seed" \
          "$PY -m revision.training.train --model ours --graph-variant $v --seed $seed"
    done
    job "ours_top20_legacy_main_seed$seed" "$PY -m revision.training.train --model ours --fine-mode legacy --seed $seed"
  done
}
jobs_ablation() {
  local seed ab
  for seed in $IMPACT_SEEDS; do for ab in wo_gp wo_in; do
    job "ours_top20_first_degree_main_${ab}_seed$seed" "$PY -m revision.training.train --model ours --ablation $ab --seed $seed"
  done; done
}
jobs_ft() {
  local seed k
  for seed in $SEEDS; do job "indobert_ft_seed$seed" "$PY -m revision.training.train_indobert_ft --seed $seed"; done
  for k in $KS; do for seed in $SEEDS; do
    job "indobert_ft_k${k}_seed$seed" "$PY -m revision.training.train_indobert_ft --k-shot $k --seed $seed"
  done; done
}

run_jobs() {  # <label> <parallel>  (job lines on stdin)
  $PY -m revision.jobs --label "$1" --jobs "$2" --log-dir "$LOG_DIR"
  local rc=$?
  [[ $rc -eq 130 ]] && exit 130
  [[ $rc -ne 0 ]] && FAILED=1
  return 0
}

stage_textonly() { jobs_main text_only | run_jobs "full-scale text_only" "$JOBS"
                   jobs_fewshot text_only | run_jobs "few-shot text_only" "$FEWSHOT_JOBS"; }
stage_main()     { jobs_main ours text_only | run_jobs "full-scale" "$JOBS"; }
stage_original() { jobs_original | run_jobs "full-scale original KAPALM" "$JOBS"; }
stage_fewshot()  { jobs_fewshot ours original text_only | run_jobs "few-shot" "$FEWSHOT_JOBS"; }
stage_fewshot_ours()     { jobs_fewshot ours | run_jobs "few-shot ours" "$FEWSHOT_JOBS"; }
stage_fewshot_original() { jobs_fewshot original | run_jobs "few-shot original" "$FEWSHOT_JOBS"; }
stage_impact()   { jobs_impact | run_jobs "impact" "$JOBS"; }
stage_ablation() { jobs_ablation | run_jobs "ablation" "$JOBS"; }
stage_ft()       { jobs_ft | run_jobs "indobert-ft" "$JOBS"; }
stage_analyze()  { step significance  $PY -m revision.analysis.significance
                   step kg_impact     $PY -m revision.analysis.kg_impact
                   step efficiency    $PY -m revision.analysis.efficiency
                   step dataset_bias  $PY -m revision.analysis.dataset_bias; }

# ------------------------------------------------------------------ all
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "$c"; done; kill -TERM "$1" 2>/dev/null; }

stage_all() {
  ( stage_kg ) > "$LOG_DIR/kg_stage.log" 2>&1 &
  local kg_pid=$!
  # background jobs ignore Ctrl+C in scripts, so stop the KG stage explicitly
  trap 'say "stopping KG stage..."; kill_tree '"$kg_pid"'; wait '"$kg_pid"' 2>/dev/null; exit 130' INT TERM
  say "KG stage started in the background (progress: tail -f $LOG_DIR/kg_stage.log)"

  stage_splits
  stage_features || { say "feature caching failed, see $LOG_DIR/features.log"; kill_tree "$kg_pid"; exit 1; }
  stage_textonly

  say "waiting for the KG stage to finish (tail -f $LOG_DIR/kg_stage.log)"
  wait "$kg_pid"; local rc=$?
  trap - INT TERM
  if [[ $rc -ne 0 ]]; then
    tail -3 "$LOG_DIR/kg_stage.log"
    say "KG stage did not finish (exit $rc). Fix the cause above and re-run; finished work is kept."
    exit "$rc"
  fi
  stage_main
  stage_fewshot
  stage_impact
  stage_ablation
  stage_original
  stage_analyze
}

for stage in ${@:-all}; do
  "stage_$stage" || { say "stage $stage failed"; exit 1; }
done
if [[ $FAILED -ne 0 ]]; then
  say "Finished, but some training runs failed (listed above). Re-run the same command to retry them."
  exit 1
fi
say "All requested stages finished."
