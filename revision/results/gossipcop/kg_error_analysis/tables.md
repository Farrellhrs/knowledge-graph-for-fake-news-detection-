## Table R1. Entity extraction (BERT NER)

| | All | Indonesian | Malay |
|---|---|---|---|
| Articles | 20615 | - | - |
| Raw NER spans | 59609 | - | - |
| Kept mentions (score>0.5, len>2) | 49464 | - | - |
| Kept mentions / article (mean) | 2.4 | - | - |
| Articles with no kept mention (%) | 3.69 | - | - |
| Kept mentions that are dates/numbers/quantities (%) | 0.0 | - | - |
| Kept mentions that are sub-word fragments (%) | 15.06 | - | - |

## Table R2. LLM normalization

| Metric | Value |
|---|---|
| Unique mentions | 15356 |
| Changed by LLM | 5702 (37.13%) |
| Mentions with a Wikidata candidate - raw | 80.76% |
| Mentions with a Wikidata candidate - normalized | 86.43% |
| Links rescued by normalization | 3169 |
| Links lost by normalization | 373 |
| Same top-1 QID (raw vs normalized, both linked) | 93.44% |

## Table R3. Wikidata linking

| | All | Indonesian | Malay |
|---|---|---|---|
| Entities after normalization/dedup | 49292 | - | - |
| Failed to map to Wikidata (%) | 13.57 | - | - |
| Request failures after retries | 0 | - | - |
| Linked entities / article | 2.07 | - | - |
| Articles with a non-empty KG (%) | 93.61 | - | - |
| Linked items with an Indonesian label (%) | 47.4 | - | - |
| Linked items with a Malay label (%) | 40.63 | - | - |
| Links: plausible (%) | 50.43 | 0 | 0 |
| Links: suspicious (%) | 24.83 | 0 | 0 |
| Links: likely_incorrect (%) | 24.74 | 0 | 0 |

## Table R4. Neighbourhood size and noise

| | Level 1 | Level 2 |
|---|---|---|
| Entity neighbours per main entity (median) | 5.0 | 12.0 |
| Entity neighbours (95th pct.) | 11.0 | 35.0 |
| Relations that are external identifiers (%) | 40.34 | 24.37 |
| Relations with literal (non-entity) values (%) | 55.56 | 39.49 |

Main entities with empty level-1 neighbourhood: 1.4%; subgraphs with >=1 failed request: 0.19%.

After top-N pruning: main entities surviving 85.55% (mean), literal nodes 0.46% of kept nodes.
