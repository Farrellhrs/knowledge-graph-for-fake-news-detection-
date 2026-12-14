# Revision experiments: IndoMalayHoax-56k

Code for the reviewer-requested analyses, run on the new 56,124-article dataset
`dataset/indomalayhoax_56k.csv` (Git LFS; columns `text`, `label`, `source`; run `git lfs pull` after cloning),
and on the English benchmarks Politifact and GossipCop. It runs on Apple Silicon (MPS), CUDA or CPU.

- Training settings of the paper (Section 4.2) mapped to code: [`IMPLEMENTATION_DETAILS.md`](IMPLEMENTATION_DETAILS.md)
- Per-seed predictions and metrics of every run: `results[/<dataset>]/runs/<run>_seed<seed>/`
  (`test_predictions.csv`, `val_predictions.csv`, `results.json`, `training_log.csv`)

| Reviewer comment | Where it is answered | Output |
|---|---|---|
| Wikidata coverage for local entities; how many entities fail to map; NER and LLM-normalization error analysis | `kg_pipeline/s5_error_analysis.py`, `kg_pipeline/s6_link_judge.py` | `results/kg_error_analysis/{tables.md, summary.json, link_precision.json}` |
| Noise in level-1 / level-2 neighbourhoods | `s5_error_analysis.py` (neighbourhood + pruning sections) | Table R4 in `tables.md` |
| How incorrect linking affects downstream performance | `kg_pipeline/s7_graph_variants.py` + `analysis/kg_impact.py` | `results/kg_impact/{stratified_f1.csv, link_corruption.csv}` |
| Significance of the small F1 gain (multiple runs, bootstrap / paired t-test) | `analysis/significance.py` over the 10 shared seeds, full-scale + few-shot | `results/significance/significance.md` (fake-class F1), `significance_macro_f1.md`, `significance_accuracy.md` |
| Fully fine-tuned XLM-R encoder inside IndoMalayKAPALM, matched XLM-R-alone control, wrong links with XLM-R | `analysis/xlmr_ft.py` | `results/significance/{xlmr_ft_paired, xlmr_ft_paired_english, xlmr_ft_vs_all, xlmr_ft_vs_xlmr_alone_fewshot, wronglinks_xlmr}.json` |
| Comparison with the co-authors' fully fine-tuned baselines (RoBERTa, XLM-R, IndoBERT, DeBERTa-v3) | `analysis/baselines.py` | `results/friend_comparison/` |
| English benchmarks | `KAPALM_DATA=politifact` / `gossipcop` with the same scripts | `results/politifact/`, `results/gossipcop/` |

## Setup

```bash
conda create -n kapalm python=3.12 -y
conda activate kapalm
pip install -r revision/requirements.txt
cp .env.example .env       # once; then put your key in .env (OPENAI_API_KEY=...)
```

`.env` (git-ignored) is loaded automatically by every script and by `run_all.sh`; anything already exported in your shell takes precedence.
Large artifacts go to `../work/` (outside the repo). Override it with `KAPALM_WORK=/path`, and point to the dataset with `KAPALM_DATASET=/path.csv`.
Article `id` is the row index of the CSV.

## Running

Run from the repo root. Every stage is resumable, so re-running skips finished work.
The old scripts are replaced as follows:

| Before | Now |
|---|---|
| `preprocess/preprocess_dataset_improved_indo.py` | `bash revision/run_all.sh kg` |
| `full_scale/indomalay/kapalm_training_binary_indomalay_fullscale.py` | `bash revision/run_all.sh main` |
| `few_shot/indomalay/kapalm_training_binary_indomalay_fewshot.py` | `bash revision/run_all.sh fewshot` |
| `original_kapalm/...` | included in `main` and `fewshot` (`--model original`) |

**Everything, start to finish** (from the repo root):

```bash
conda activate kapalm
caffeinate -i bash revision/run_all.sh
```

- The knowledge-graph stage (network-bound) runs in the background. Meanwhile the splits, feature cache and text-only baselines (GPU) run in the foreground. Then come full-scale, few-shot, impact and analysis.
- Progress of the background stage: `tail -f ../work/logs/kg_stage.log`. Each step and each training run has its own log in `../work/logs/`.
- **Stop with Ctrl+C at any time and run the same command again to continue.** Finished steps and runs are skipped; full-scale runs resume from their last epoch; interrupted few-shot runs (a few minutes each) restart.
- If a training run fails, the others continue. Failures are listed at the end, and re-running retries only those.

**Parallelism** (the old `--parallel --workers N`). Set these as environment variables or in `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `WORKERS` | 8 | concurrent LLM / Wikidata requests in the KG stage |
| `KAPALM_SPARQL_CONCURRENCY` | 4 | parallel Wikidata SPARQL queries (Wikidata allows at most 5 per client) |
| `JOBS` | 1 | full-scale training runs at once (each one already keeps the GPU busy) |
| `FEWSHOT_JOBS` | 1 | few-shot training runs at once (2 runs of unpruned KAPALM do not fit in 24 GB) |

**Individual stages**: `bash revision/run_all.sh <stage> [<stage> ...]` with stages `kg`, `splits`, `features`, `textonly`, `main`, `fewshot`, `impact`, `ablation`, `original`, `ft` (optional standard IndoBERT fine-tuning), `analyze`.

**Cloud GPUs**: `revision/runpod/` packs the code, graphs and features (`pack.sh`, `pack_english.sh`), sets up a pod
(`setup.sh`) and runs a share of the work on it (`run_pod.sh`, `queue.sh`). Results land in the same `results/` layout.

**XLM-R and co-author analyses** (after the runs exist):

```bash
python -m revision.analysis.xlmr_ft                     # all XLM-R significance tests
python -m revision.analysis.baselines summary           # vs co-author baselines from their mean ± std
python -m revision.analysis.baselines paired gossipcop --baselines-dir /path/to/coauthor/predictions
```

Offline correctness checks (seconds):

```bash
python -m revision.tests.test_offline
```

## Seeds and splits (shared with co-authors)

All models use the same 10 seeds (`config.SEEDS`, also in `results/splits/seeds.txt`):
`2870320330 3702237268 3349891312 3648936308 3768078696 4128769719 2094899680 2111109250 3661552347 2024611185`.
All reported systems have all 10 seeds, except the impact and ablation runs (first 3 seeds, `IMPACT_SEEDS`).
`run_all.sh` defaults full-scale original KAPALM to the first 5 seeds (~30 h per seed on a 24 GB M5, because its
graphs are unpruned); the reported 10 seeds were run on CUDA GPUs with `ORIGINAL_SEEDS` set to all 10.
The paired t-test pairs runs by seed, so a baseline trained with different seeds or on a
different split cannot be compared in a paired way.

- **Full-scale:** one fixed 80/10/10 stratified split (`results/splits/fullscale_split.csv`). The seed changes only initialization and data order, so all runs share the same test articles.
- **Few-shot:** the split depends on the seed, exactly as in the old few-shot script: k per class for train, k per class for val, everything else is test. `results/splits/fewshot/k{k}_seed{seed}.csv` lists the train and val ids.
- `id` is the row index of the 56k CSV (`results/splits/dataset_with_ids.csv`).

**Co-authors running baselines** (XLM-R, RoBERTa, DeBERTa, IndoBERT, ...):
1. Use these splits and seeds.
2. For every run, save predictions for *every* test article to `results/runs/<model>_seed<seed>/test_predictions.csv`, or `results/runs/<model>_k<k>_seed<seed>/test_predictions.csv` for few-shot. Columns are `id,label,pred,prob_fake`.
3. Drop the folders into `revision/results/runs/` and run `bash revision/run_all.sh analyze`. `significance.py` picks them up automatically and compares our model against each one.

Reported numbers:
- mean ± std and the paper's trimmed mean (max and min removed) over the 10 seeds
- paired t-test and Wilcoxon over seeds
- per-seed McNemar
- full-scale only: article-level and hierarchical (seed × article) bootstrap

## KG pipeline (`kg_pipeline/`)

| Stage | What it does | Notes |
|---|---|---|
| s1_ner | `cahya/bert-base-indonesian-NER`, 1500-char cut, keep score > 0.5 and len > 2 | Stores *all* spans so the filter can be analysed. Text is also cut at 510 tokens, because 1500 chars of lowercase Malay can exceed BERT's limit (the original crashed on those articles). |
| s2_normalize | LLM normalization (prompt verbatim from `graph_pipeline_indo.py`) | The original prompt contains only entity names, not article text, so we normalize each *unique* mention once. Backend is OpenAI (`OPENAI_MODEL`, default `gpt-5.6-luna`; temperature 0 if the model accepts it, `OPENAI_REASONING_EFFORT` optional) instead of Gemini. Check the model with `python -m revision.kg_pipeline.llm`. |
| s3_link | `wbsearchentities(language='en', limit=3)`, top-1, per-article duplicate-QID rule | Same as the original. Two diagnostic searches are added: raw mention (effect of normalization) and `language='id'`. |
| s4_build_graphs | 2-hop BFS subgraph per QID (30/15/7 relations, queue cap 20), compose per article, add interaction node | Faithful copy of the original builder. Each QID is fetched once, and Wikidata responses are cached in SQLite. 429/5xx errors are retried; failures are recorded instead of being silently treated as "no relations". Literal node ids use md5 rather than the per-process `hash()`. |
| s5_error_analysis | NER / normalization / linking / neighbourhood / pruning statistics, by language | Automatic link-plausibility flags: disambiguation/list targets, date/number mentions, NER type vs. P31 class hierarchy, label similarity. |
| s6_link_judge | Stratified sample of 600 links: annotation sheet for humans, LLM judge, precision with Wilson and stratified CIs, kappa | Please have a native speaker fill `link_annotation_sheet.csv` (`human_link_correct`, `human_norm_correct`), then re-run `score`. Human labels are much stronger evidence for the paper than the LLM judge alone. |
| s7_graph_variants | `noise_p{25,50,100}`, `filtered`, `filtered_strict`, `raw_links` graph sets | Controlled interventions on linking quality. |

## Training (`training/`)

`train.py --model {ours, original, text_only}` reproduces the original training procedure:
- IndoBERT, frozen except the last layer, using `pooler_output`
- coarse and fine GATs
- AdamW with lr 1e-5, 500 warmup steps, linear decay over 100 epochs, batch size 32
- best checkpoint chosen by validation F1, then evaluated on test

`text_only` is the matched baseline: same encoder, trainable layer and MLP, but no graph. `train_indobert_ft.py` is standard full fine-tuning.
Full-scale runs share one fixed 80/10/10 split (seed 42); only the training seed varies.
`--k-shot k` runs the old few-shot protocol: 50 epochs, 100 warmup steps, best validation checkpoint.

### Differences from the submitted code (please describe these in the paper)

1. **First-degree pruning bug fixed.** The full-scale script called `first_degree_pruning(G, [])`. That returned the coarse graph unchanged, so the "fine-grained" graph was identical to the coarse one. The default `--fine-mode first_degree` keeps the main entities plus their first-degree neighbours, as the paper and `ablation_study/` describe. `--fine-mode legacy` reproduces the old behaviour, and the `impact` stage runs it so both can be reported.
2. **Articles without a KG are kept** (zero graph vectors) rather than dropped, so every model sees the same test articles. The original collate also had a latent misalignment bug for missing graphs; it is fixed here and covered by a test.
3. **Frozen-layer feature cache.** Layers 0–10 are frozen, so their outputs are computed once (`precompute_features.py`). The only side effect is that dropout inside frozen layers is off, and this applies to all compared models. `--no-feature-cache` runs the original end-to-end path.
4. **Batched GATs.** These are numerically identical to the per-graph loop (tested).
5. **Mixed precision.** bf16 autocast on MPS for the transformer layer; fp16 + GradScaler on CUDA as before.
6. **Length-grouped batching** (`--batching length_grouped`, the default for every model). The corpus mixes ~17-token Indonesian headlines with 512-token Malay articles, so random batches pad almost everything to 512. Each epoch shuffles all articles, sorts them by length within mega-batches of 50 × 32, and shuffles the batch order (the same idea as Hugging Face's `group_by_length`). On the training split this cuts the token slots per epoch from 23.0M to 12.0M (1.9× less compute). `--batching random` restores the original batching.

7. **Attentive graph pooling implemented as the paper describes.** In the submitted code the multi-head attention in `AttentiveGraphPooling` was created but never called, so the fine branch was mean pooling + Linear. The revision applies 8-head self-attention over each graph's nodes (Q = K = V = GAT output), then the mean, then Linear (paper eq. 4 and 8; 8 heads per §4.2). The **w/o GP** ablation now means "mean pooling instead of attentive pooling". The submitted code's w/o GP (drop the whole fine branch) is still available as `--ablation no_fine`.
8. **Resume fix.** Resumed full-scale runs restore the CPU random state correctly (an earlier version crashed on resume).

## Paper text to update

The pipeline follows the paper's method. These places in the manuscript disagree with the code that produced the results, or with the revision:

| Paper | Should say |
|---|---|
| §3.1: normalization with Gemini | OpenAI `gpt-5.6-luna`, same prompt, one call per unique mention |
| §3.3 "e.g. N = 100"; §3.6 N_top = 25 | **N = 20** (used for all reported results) |
| §3.4: first-degree pruning removes degree-1 (leaf) nodes | Keep the main entities plus their first-degree neighbours (eq. 1 in §3.5, as implemented). §3.4 contradicts eq. 1. |
| §4.2: "Adam", "batch size 10" | AdamW, batch size 32 |
| §4.2: number of epochs missing | 100 epochs (few-shot 50), checkpoint with best validation F1 tested |
| §4.2: hardware RTX 4070 Super | Revision: Apple M5 MacBook Pro (MPS, bf16); frozen IndoBERT layers cached; length-grouped batching |
| §4.1 / Table 2: 34,910 articles, 3,827 Malay, 4 sources | 56,124 articles (18,705 Indonesian from CNN/Kompas/Tempo/TurnBackHoax, 37,419 Malay from `malaya`); new averages from `results/kg_error_analysis` |
| §4.1 few-shot: "randomly select k news articles" | k articles **per class** for train and for validation |
| §1 / contributions: X× memory, Y% time, < N nodes | `results/efficiency/tables.md` |
| Tables 3–4, abstract, §1: 92.66 / 92.55 / 92.53 | new 10-seed means ± std and p-values from `results/significance/significance.md` |
| Dataset bias (contributions) | `results/dataset_bias/tables.md` |

## Statistics (`analysis/significance.py`)

For each pair of systems:
- seed-level mean ± std
- trimmed mean (max and min removed), as in the paper
- paired t-test and Wilcoxon over the shared seeds (10; 5 for full-scale original KAPALM)
- per-seed exact McNemar
- full-scale only: paired bootstrap over test articles, and hierarchical bootstrap over seeds × articles (the primary test)
- few-shot: the paired t-test is the primary test, because test sets differ between seeds
- Holm correction within each setting

## Known issues

- Two `test_predictions.csv` files are truncated, because their copy from the GPU pod was interrupted:
  `results/politifact/runs/xlmr_ft_k100_seed3648936308/` (16,616 of 20,751 test rows) and
  `results/runs/ours_top20_first_degree_main_k2_xlmr_ft_seed3661552347/` (31,006 of 56,116 rows). Their `results.json`
  files were written by the training runs themselves and are complete. The paired tests that need per-article
  predictions (`analysis/xlmr_ft.py`) skip these seeds, so Politifact k=100 (XLM-R alone) and IndoMalayHoax-56k
  k=2 (IndoMalayKAPALM + XLM-R) are tested on 9 seeds.
