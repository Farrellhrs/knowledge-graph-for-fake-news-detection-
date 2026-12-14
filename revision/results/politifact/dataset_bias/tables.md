## Label by source

| Source | Articles | Fake share |
|---|---|---|
| politifact | 21151 | 0.556 |

Cramér's V(source, label) = nan; V(language, label) = nan. Indonesian label fully determined by source: False.

## Shallow baselines (test F1, fake class)

| Features | F1 | Macro-F1 | F1 Indonesian | F1 Malay |
|---|---|---|---|---|
| majority class | 71.45 | 35.72 | nan | nan |
| language only | 71.45 | 35.72 | nan | nan |
| length / format features | 67.49 | 55.61 | nan | nan |
| TF-IDF word 1-2 grams | 74.39 | 71.90 | nan | nan |
| TF-IDF char 2-5 grams | 74.57 | 71.97 | nan | nan |

Top fake cues: no, wrong, posts, wrongly, didnt, false, not, posts no, falsely, facebook, claim, facebook posts, viral, claims, image
Top real cues: yes, right, correct, half, more, obama https, in, than, percent, says donald, since, factchecks 2008, million, 2008, of
Test articles duplicated in train (after normalisation): 0 (0.00%)
