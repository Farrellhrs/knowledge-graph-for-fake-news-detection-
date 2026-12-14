## Label by source

| Source | Articles | Fake share |
|---|---|---|
| cnn | 4581 | 0.000 |
| kompas | 2744 | 0.000 |
| malaya | 37419 | 0.331 |
| tempo | 4779 | 0.000 |
| turnbackhoax | 6601 | 1.000 |

Cramér's V(source, label) = 0.5834; V(language, label) = 0.0215. Indonesian label fully determined by source: True.

## Shallow baselines (test F1, fake class)

| Features | F1 | Macro-F1 | F1 Indonesian | F1 Malay |
|---|---|---|---|---|
| majority class | 0.00 | 39.81 | nan | nan |
| language only | 0.00 | 39.81 | 0.00 | 0.00 |
| length / format features | 24.30 | 53.02 | 57.61 | 0.00 |
| TF-IDF word 1-2 grams | 87.01 | 90.47 | 88.89 | 86.03 |
| TF-IDF char 2-5 grams | 87.22 | 90.57 | 93.23 | 84.08 |

Top fake cues: 2016, video, clinton, sumber, oktober, november 2016, november, foto, anti, artikel, bukit, oktober 2016, oleh, orang dalam, hillary
Top real cues: politik, mr, katanya, soal, musim, breitbart, 2017, di twitter, kata, dpr, pada hari, twitter, episod, encik, parpol
Test articles duplicated in train (after normalisation): 0 (0.00%)
