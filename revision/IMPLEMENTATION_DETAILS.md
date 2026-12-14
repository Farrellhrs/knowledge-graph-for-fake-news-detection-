# Implementation details (paper Section 4.2)

This file restates Section 4.2 (*Implementation Details*) of the revised manuscript and links each setting to the code
and command-line flags that produced the reported results. Defaults live in `revision/config.py` and
`revision/training/train.py`.

## Section 4.2 as in the paper

> All KAPALM variants share the same training procedure: AdamW with learning rate 10⁻⁵, a linear schedule with
> 500 warm-up steps, batch size 32, gradient clipping at 1.0, and bf16 mixed precision. Full-scale models are
> trained for 100 epochs and few-shot models for 50 epochs (100 warm-up steps), and the checkpoint with the best
> validation F1 is evaluated on the test set. The coarse-grained GAT has 8 heads and hidden size 768, the
> fine-grained GAT 4 heads, the attentive pooling 8 heads, and the dropout rate is 0.3 in the GATs and in the
> fusion MLP. The impact and ablation experiments (Sections 4.7 and 4.8) use the first three seeds. Experiments
> ran on an Apple MacBook Pro with an M5 chip and 24 GB of unified memory (PyTorch MPS backend) and on single
> NVIDIA RTX 3090 (24 GB) and A40 (48 GB) GPUs; all efficiency comparisons in Section 4.9 are made on the same GPU
> type. Code, configuration and the per-seed results are released with the paper.

## Where each setting lives

| Setting | Value | Code |
|---|---|---|
| Text encoder | `indolem/indobert-base-uncased` (IndoMalayHoax-56k), `bert-base-uncased` (Politifact, GossipCop); frozen except the last layer, `pooler_output` | `config.TEXT_MODEL`, `training/models.py` |
| Optimizer | AdamW, lr 1e-5 | `train.py --lr` |
| Schedule | linear decay, 500 warm-up steps (few-shot: 100) | `train.py` |
| Batch size | 32 | `train.py --batch-size` |
| Gradient clipping | 1.0 | `train.py` |
| Mixed precision | bf16 autocast on MPS; fp16 + GradScaler on CUDA | `train.py --amp auto` |
| Epochs | 100 full-scale, 50 few-shot | `train.py --epochs` |
| Model selection | checkpoint with the best validation F1, evaluated once on test | `train.py` |
| Coarse-grained GAT | 8 heads, hidden size 768 | `training/models.py` |
| Fine-grained GAT | 4 heads | `training/models.py` |
| Attentive graph pooling | 8-head self-attention over nodes, then mean, then Linear | `training/models.py` (`AttentiveGraphPooling`) |
| Dropout | 0.3 in the GATs and the fusion MLP | `training/models.py` |
| Graph pruning | top-20 nodes by centrality (coarse); main entities + first-degree neighbours (fine) | `train.py --top-n 20 --fine-mode first_degree` |
| Seeds | 10 shared seeds (`results/splits/seeds.txt`); impact and ablation runs use the first 3 | `config.SEEDS`, `config.IMPACT_SEEDS` |
| Splits | full-scale: fixed 80/10/10 stratified split; few-shot: k articles per class for train and for validation | `results/splits/` |
| Batching | length-grouped batches (same idea as Hugging Face `group_by_length`) | `train.py --batching length_grouped` |
| Frozen-layer cache | outputs of the frozen IndoBERT layers computed once | `training/precompute_features.py` |

### IndoMalayKAPALM with a fully fine-tuned XLM-RoBERTa encoder (paper Section 4.4)

| Setting | Value |
|---|---|
| Encoder | `xlm-roberta-base`, all layers trained |
| Optimizer | AdamW: encoder lr 2e-5, graph and fusion layers lr 1e-4, weight decay 0.01 |
| Schedule | 4 epochs, 10% linear warm-up |
| Batch, length | batch size 16, maximum length 512, bf16 |
| Command | `python -m revision.training.train --model ours --encoder xlm-roberta-base --full-finetune --seed S [--k-shot k]` |
| Matched control (XLM-R alone, same recipe) | `python -m revision.training.train_indobert_ft --model-name xlm-roberta-base --seed S [--k-shot k]` |
| Wrong-link variants | add `--graph-variant noise_p100` or `--graph-variant filtered` (first 3 seeds) |

## Hardware

| Machine | Used for |
|---|---|
| Apple MacBook Pro M5, 24 GB unified memory (MPS) | knowledge-graph pipeline; IndoMalayHoax-56k IndoMalayKAPALM and text-only runs (full-scale and few-shot) |
| NVIDIA RTX 3090 24 GB and A40 48 GB (RunPod) | original KAPALM, impact and ablation runs, all Politifact and GossipCop runs, all XLM-R runs, the self-hosted LLM link judge (`revision/runpod/`) |

The efficiency numbers in the paper compare systems on the same GPU type (`results/efficiency/tables.md`).

## Reproducing the reported numbers

```bash
bash revision/run_all.sh                          # KG pipeline, all IndoBERT-based runs, significance tables
KAPALM_DATA=politifact bash revision/run_all.sh   # English benchmarks (same for gossipcop)
python -m revision.analysis.xlmr_ft               # XLM-R fully fine-tuned variant: all significance tests
python -m revision.analysis.baselines             # comparison with the co-authors' fine-tuned baselines
```

Per-seed predictions for every run are in `results[/<dataset>]/runs/<run>_seed<seed>/test_predictions.csv`
(columns `id,label,pred,prob_fake`), next to `results.json` (all metrics), `training_log.csv` (per-epoch loss and
validation scores) and `val_predictions.csv`.
