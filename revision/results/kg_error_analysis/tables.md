## Table R1. Entity extraction (BERT NER)

| | All | Indonesian | Malay |
|---|---|---|---|
| Articles | 56124 | 18705 | 37419 |
| Raw NER spans | 957064 | 54878 | 902186 |
| Kept mentions (score>0.5, len>2) | 623967 | 45860 | 578107 |
| Kept mentions / article (mean) | 11.12 | 2.45 | 15.45 |
| Articles with no kept mention (%) | 1.81 | 3.35 | 1.04 |
| Kept mentions that are dates/numbers/quantities (%) | 21.44 | 8.05 | 22.5 |
| Kept mentions that are sub-word fragments (%) | 2.48 | 1.04 | 2.6 |

## Table R2. LLM normalization

| Metric | Value |
|---|---|
| Unique mentions | 106626 |
| Changed by LLM | 104958 (98.44%) |
| Mentions with a Wikidata candidate - raw | 79.82% |
| Mentions with a Wikidata candidate - normalized | 89.18% |
| Links rescued by normalization | 53229 |
| Links lost by normalization | 7259 |
| Same top-1 QID (raw vs normalized, both linked) | 75.09% |

## Table R3. Wikidata linking

| | All | Indonesian | Malay |
|---|---|---|---|
| Entities after normalization/dedup | 491468 | 45641 | 445827 |
| Failed to map to Wikidata (%) | 10.82 | 18.74 | 10.01 |
| Request failures after retries | 0 | 0 | 0 |
| Linked entities / article | 7.76 | 1.98 | 10.64 |
| Articles with a non-empty KG (%) | 95.94 | 90.91 | 98.46 |
| Linked items with an Indonesian label (%) | 44.31 | 56.02 | 43.22 |
| Linked items with a Malay label (%) | 39.96 | 45.59 | 39.44 |
| Links: plausible (%) | 21.63 | 43.25 | 19.61 |
| Links: suspicious (%) | 28.03 | 15.22 | 29.22 |
| Links: likely_incorrect (%) | 50.34 | 41.53 | 51.16 |

## Table R4. Neighbourhood size and noise

| | Level 1 | Level 2 |
|---|---|---|
| Entity neighbours per main entity (median) | 4.0 | 11.0 |
| Entity neighbours (95th pct.) | 11.0 | 33.0 |
| Relations that are external identifiers (%) | 35.15 | 22.18 |
| Relations with literal (non-entity) values (%) | 53.65 | 38.95 |

Main entities with empty level-1 neighbourhood: 0.93%; subgraphs with >=1 failed request: 0.27%.

After top-N pruning: main entities surviving 63.49% (mean), literal nodes 0.38% of kept nodes.
