# IndoMalayKAPALM — Knowledge Graph-Augmented Fake News Detection

A lightweight adaptation of **KAPALM** (Knowledge grAPh Augmented Language Model, Ma et al. 2023) for fake news detection in **Indonesian and Malay**, evaluated cross-lingually on PolitiFact, GossipCop, and our new **IndoMalayHoax** dataset (34,910 articles). The model fuses BERT/IndoBERT text embeddings with coarse- and fine-grained knowledge-graph representations built from Wikidata, made efficient through **centrality-based graph pruning** and compact GATs — small enough to train on a 16 GB RAM machine with a single consumer GPU.

> Research conducted at Telkom University, School of Computing (Wiharja, Maharani, Habibie, Tedjasukmana, Richasdy, Yakub).

> **Revised version (IndoMalayHoax-56k).** The code, data and per-seed results of the revised manuscript are in
> [`revision/`](revision/README.md): the 56,124-article dataset (`dataset/indomalayhoax_56k.csv`, Git LFS), the
> knowledge-graph pipeline, training code (including the fully fine-tuned XLM-RoBERTa variant and its matched
> control), significance tests, wrong-link experiments, predictions of every run on all 10 seeds, and the
> implementation details of Section 4.2 ([`revision/IMPLEMENTATION_DETAILS.md`](revision/IMPLEMENTATION_DETAILS.md)).
> The description below is of the originally submitted version.

## Architecture

```
News text ──► BERT / IndoBERT (frozen except last layer) ──► h_text ∈ R⁷⁶⁸
                                                                        │
Entities ──► NER (BERT) ──► LLM entity normalization                    │
          ──► Wikidata linking (SPARQL + API, 2-hop)                    ├─► concat ∈ R¹³⁴⁴ ──► MLP ──► real / fake
          ──► per-article knowledge graph                               │
                │                                                       │
                ├─► centrality pruning (top-N) ─► 2-layer GAT           │
                │     + interaction node ───────► h_coarse ∈ R³⁸⁴ ──────┤
                │                                                       │
                └─► first-degree pruning ─► lightweight GAT             │
                      + attentive pooling ──────► h_fine ∈ R¹⁹² ────────┘
```

Key design decisions vs. original KAPALM:

- **Centrality-based pruning** — keep only the top-N degree-centrality nodes per graph (N is a tunable hyperparameter; see below), then prune first-degree (single-edge) nodes. Graphs shrink to under a few hundred nodes, enabling low-resource hardware.
- **Compact GATs** — coarse encoder: 2-layer GAT, 8 heads, hidden 768 → output 384; fine encoder: half the heads (4), quarter the hidden size (192), attentive multi-head pooling instead of mean pooling.
- **Interaction node** — a learnable global-context embedding added to the pooled coarse representation.
- **Late-fusion MLP** — `concat(h_text, h_coarse, h_fine)` → 768 ReLU + dropout 0.3 → binary softmax, trained with AdamW, lr 1e-5.

## Datasets

| Statistic | PolitiFact | GossipCop | IndoMalayHoax |
|---|---|---|---|
| True news | 442 | 9,714 | 12,283 |
| Fake news | 371 | 4,415 | 22,627 |
| Total | 813 | 14,129 | 34,910 |
| Avg words/article | 1,449 | 576 | 19.84 |
| Avg entities/article | 55 | 29 | 4.11 |

**IndoMalayHoax** is a new resource we constructed from CNN Indonesia, Kompas, Tempo, and TurnBackHoax (31,083 Indonesian + 3,827 Malay articles). It ships in this repo as `dataset/dataset_indo_malay__filtered_46k_no_dup.csv` (`id`, `fulltext`, `label`). English benchmarks are in `dataset/politifact_01.csv` and `dataset/gossipcop_01.csv`.

## Results

F1 (Hoax class), mean ± std over 10 random seeds for few-shot; full-scale is an 80/10/10 split. Complete logs in [`docs/experiment_log.xlsx`](docs/experiment_log.xlsx).

### IndoMalayHoax (ours: IndoBERT text encoder)

| Model | 2-shot | 4-shot | 8-shot | 16-shot | 100-shot | Full-scale |
|---|---|---|---|---|---|---|
| KAPALM (original) | 57.69 ± 14.5 | 58.64 ± 13.5 | 60.84 ± 12.4 | 68.26 ± 6.6 | 77.05 ± 2.0 | 92.55 |
| XLM-RoBERTa | 58.24 | 74.97 | 72.04 | 79.18 | 82.08 | 91.58 |
| RoBERTa | 65.87 | 73.35 | 73.58 | 78.98 | 83.86 | 90.82 |
| IndoBERT | 60.40 | 67.04 | 74.93 | 79.85 | 84.28 | 91.42 |
| DeBERTa | 70.05 | 73.03 | 76.51 | 78.67 | 82.84 | 91.23 |
| **IndoMalayKAPALM (ours)** | 56.56 ± 16.7 | 60.12 ± 13.1 | 60.48 ± 11.3 | 68.06 ± 5.2 | 77.78 ± 1.6 | **92.74** |

**Ours delivers the best full-scale result on IndoMalayHoax**, edging out the original KAPALM while being substantially lighter. Pure transformer baselines dominate in extreme few-shot regimes, where graph encoders can't yet learn useful structure.

### English benchmarks (full-scale F1, hoax class)

| Model | PolitiFact | GossipCop |
|---|---|---|
| **IndoMalayKAPALM (ours)** | 75.37 | 68.87 |
| XLM-RoBERTa | 70.22 | 69.24 |
| RoBERTa | 71.87 | 69.89 |
| DeBERTa | 72.20 | 69.26 |

Competitive with strong transformer baselines on PolitiFact; the compact degree-only node features trade some accuracy for large efficiency gains (see paper §4.4 for the analysis).

### Centrality top-N sensitivity (full-scale F1)

| Dataset | N=20 | N=50 | N=75 | N=100 |
|---|---|---|---|---|
| IndoMalayHoax | **92.74** | 92.63 | 92.66 | 92.57 |
| PolitiFact | 75.06 | 74.77 | 75.09 | **75.37** |
| GossipCop | 68.60 | 68.52 | **68.87** | 68.66 |

Short, entity-sparse IndoMalay articles need only N=20; long English articles benefit from larger graphs.

### Ablation (full-scale F1)

| Dataset | Full model | w/o Graph Pooling | w/o Interaction Node |
|---|---|---|---|
| IndoMalayHoax | 92.74 | 91.63 | 91.68 |
| PolitiFact | 75.37 | 73.54 | 74.24 |
| GossipCop | 68.87 | 68.45 | 69.42 |

Both attentive graph pooling and the interaction node contribute on IndoMalayHoax and PolitiFact.

## Repository Structure

```
├── dataset/                  # Canonical datasets (single copy of each)
│   ├── dataset_indo_malay__filtered_46k_no_dup.csv   # IndoMalayHoax (34,910 rows)
│   ├── politifact_01.csv
│   └── gossipcop_01.csv
├── preprocess/               # Text → entities → Wikidata → per-article KG (.gpickle)
│   ├── graph_pipeline.py         # NER + LLM entity normalization + Wikidata linking (English)
│   ├── graph_pipeline_indo.py    # Indonesian/Malay variant
│   ├── preprocess_dataset_improved.py / *_indo.py    # Batch runners (multiprocessing)
│   ├── kapalm_model.py
│   └── graph_io_utils.py
├── original_kapalm/          # Faithful KAPALM recreation (baseline)
│   ├── full_scale/
│   └── few_shot/
├── full_scale/               # IndoMalayKAPALM with centrality pruning — 80/10/10 training
│   ├── politifact/  gossipcop/  indomalay/            # scripts + logs + reports
├── few_shot/                 # k ∈ {2,4,8,16,100} protocol, 10 seeds, max/min trimmed
│   ├── politifact/  gossipcop/  indomalay/            # (result_75/ = N=75 runs)
├── ablation_study/           # w/o graph pooling & w/o interaction node experiments
│   ├── politifact/  gossipcop/  indomalay/
├── docs/experiment_log.xlsx  # Full experiment log (baselines, top-N config, ablations)
└── requirements.txt
```

## Running the Pipeline

**1. Build knowledge graphs** (requires a Gemini API key for entity normalization):

```bash
export GEMINI_API_KEY="your-key-here"
cd preprocess
python preprocess_dataset_improved.py          # English datasets
python preprocess_dataset_improved_indo.py     # IndoMalayHoax
```

This extracts entities with BERT NER, normalizes them via Gemini, links them to Wikidata (SPARQL + REST API), and builds 2-hop knowledge graphs saved as `processed_graphs_<dataset>/successful/graph_<id>.gpickle`.

**2. Train full-scale:**

```bash
cd full_scale/indomalay        # or politifact / gossipcop
python kapalm_training_binary_indomalay_fullscale.py
```

**3. Few-shot protocol** (k ∈ {2, 4, 8, 16, 100}, 10 seeds, max–min trimmed averaging):

```bash
cd few_shot/indomalay
python kapalm_training_binary_indomalay_fewshot.py
```

**4. Ablations:**

```bash
cd ablation_study/indomalay
python run_ablation.py
```

Graphs are cached as PyTorch Geometric tensors after first load (`cache*/`), so subsequent runs are much faster.

## Hardware

All experiments ran on: Intel i7-12700K, 16 GB RAM, single consumer NVIDIA GPU. The pruning strategy exists precisely to make KG-augmented detection feasible at this scale.

## Citation

Paper: *IndoMalayKAPALM: Knowledge Graph-Augmented Language Model for Indonesian and Malaysian Fake News Detection* (Wiharja et al., under review). Original KAPALM: Ma et al., "KAPALM: Knowledge grAPh enhAnced Language Model for fake news detection", Findings of EMNLP 2023.
