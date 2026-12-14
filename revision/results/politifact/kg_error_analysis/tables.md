## Table R1. Entity extraction (BERT NER)

| | All | Indonesian | Malay |
|---|---|---|---|
| Articles | 21151 | - | - |
| Raw NER spans | 57624 | - | - |
| Kept mentions (score>0.5, len>2) | 51187 | - | - |
| Kept mentions / article (mean) | 2.42 | - | - |
| Articles with no kept mention (%) | 2.78 | - | - |
| Kept mentions that are dates/numbers/quantities (%) | 0.0 | - | - |
| Kept mentions that are sub-word fragments (%) | 7.37 | - | - |

## Table R2. LLM normalization

| Metric | Value |
|---|---|
| Unique mentions | 10967 |
| Changed by LLM | 3590 (32.73%) |
| Mentions with a Wikidata candidate - raw | 91.44% |
| Mentions with a Wikidata candidate - normalized | 94.92% |
| Links rescued by normalization | 1973 |
| Links lost by normalization | 235 |
| Same top-1 QID (raw vs normalized, both linked) | 91.73% |

## Table R3. Wikidata linking

| | All | Indonesian | Malay |
|---|---|---|---|
| Entities after normalization/dedup | 49879 | - | - |
| Failed to map to Wikidata (%) | 5.08 | - | - |
| Request failures after retries | 0 | - | - |
| Linked entities / article | 2.23 | - | - |
| Articles with a non-empty KG (%) | 95.83 | - | - |
| Linked items with an Indonesian label (%) | 51.0 | - | - |
| Linked items with a Malay label (%) | 41.0 | - | - |
| Links: plausible (%) | 70.71 | 0 | 0 |
| Links: suspicious (%) | 13.61 | 0 | 0 |
| Links: likely_incorrect (%) | 15.68 | 0 | 0 |

## Table R4. Neighbourhood size and noise

| | Level 1 | Level 2 |
|---|---|---|
| Entity neighbours per main entity (median) | 6.0 | 14.0 |
| Entity neighbours (95th pct.) | 12.0 | 35.0 |
| Relations that are external identifiers (%) | 38.74 | 21.9 |
| Relations with literal (non-entity) values (%) | 54.12 | 38.5 |

Main entities with empty level-1 neighbourhood: 1.23%; subgraphs with >=1 failed request: 0.27%.

After top-N pruning: main entities surviving 84.7% (mean), literal nodes 0.39% of kept nodes.
