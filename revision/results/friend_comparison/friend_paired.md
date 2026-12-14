# Paired tests vs the friend's baselines (F1 fake, hierarchical bootstrap 10k, Holm over the 4 baselines per system, dataset and setting)

56k: identical test articles. Politifact: articles common to both test sets (matched by normalised text).
Gossipcop: not paired (friend's row order not recoverable).

## indomalay

| setting | comparison | n | mean A | mean B | diff | 95% CI | p | p (Holm) | A better seeds |
|---|---|---|---|---|---|---|---|---|---|
| full | KAPALM (ours) vs DeBERTa (rekan) | 5613 | 89.88 | 90.07 | -0.19 | [-1.08, +0.70] | 0.6798 | 0.6798 | 4/10 |
| full | KAPALM (ours) vs IndoBERT (rekan) | 5613 | 89.88 | 91.55 | -1.67 | [-2.47, -0.87] | 0.0000 | 0.0000 | 0/10 |
| full | KAPALM (ours) vs RoBERTa (rekan) | 5613 | 89.88 | 89.23 | +0.65 | [-0.29, +1.58] | 0.1734 | 0.3468 | 10/10 |
| full | KAPALM (ours) vs XLM-R (rekan) | 5613 | 89.88 | 91.85 | -1.97 | [-2.78, -1.17] | 0.0000 | 0.0000 | 0/10 |
| full | KAPALM + XLM-R FT (ours) vs DeBERTa (rekan) | 5613 | 92.77 | 90.07 | +2.70 | [+1.98, +3.44] | 0.0000 | 0.0000 | 10/10 |
| full | KAPALM + XLM-R FT (ours) vs IndoBERT (rekan) | 5613 | 92.77 | 91.55 | +1.22 | [+0.56, +1.89] | 0.0002 | 0.0004 | 10/10 |
| full | KAPALM + XLM-R FT (ours) vs RoBERTa (rekan) | 5613 | 92.77 | 89.23 | +3.54 | [+2.79, +4.30] | 0.0000 | 0.0000 | 10/10 |
| full | KAPALM + XLM-R FT (ours) vs XLM-R (rekan) | 5613 | 92.77 | 91.85 | +0.92 | [+0.35, +1.52] | 0.0032 | 0.0032 | 10/10 |
| full | KAPALM original vs DeBERTa (rekan) | 5613 | 89.93 | 90.07 | -0.14 | [-1.03, +0.75] | 0.7598 | 0.7598 | 4/10 |
| full | KAPALM original vs IndoBERT (rekan) | 5613 | 89.93 | 91.55 | -1.62 | [-2.41, -0.83] | 0.0000 | 0.0000 | 0/10 |
| full | KAPALM original vs RoBERTa (rekan) | 5613 | 89.93 | 89.23 | +0.70 | [-0.22, +1.62] | 0.1346 | 0.2692 | 10/10 |
| full | KAPALM original vs XLM-R (rekan) | 5613 | 89.93 | 91.85 | -1.92 | [-2.74, -1.12] | 0.0002 | 0.0006 | 0/10 |
| full | Text-only BERT vs DeBERTa (rekan) | 5613 | 90.16 | 90.07 | +0.09 | [-0.78, +0.96] | 0.8400 | 0.8400 | 7/10 |
| full | Text-only BERT vs IndoBERT (rekan) | 5613 | 90.16 | 91.55 | -1.39 | [-2.23, -0.56] | 0.0012 | 0.0036 | 0/10 |
| full | Text-only BERT vs RoBERTa (rekan) | 5613 | 90.16 | 89.23 | +0.93 | [+0.01, +1.84] | 0.0464 | 0.0928 | 10/10 |
| full | Text-only BERT vs XLM-R (rekan) | 5613 | 90.16 | 91.85 | -1.69 | [-2.53, -0.87] | 0.0002 | 0.0008 | 0/10 |
| full | XLM-R FT (our settings) vs DeBERTa (rekan) | 5613 | 93.10 | 90.07 | +3.03 | [+2.35, +3.73] | 0.0000 | 0.0000 | 10/10 |
| full | XLM-R FT (our settings) vs IndoBERT (rekan) | 5613 | 93.10 | 91.55 | +1.56 | [+0.88, +2.22] | 0.0000 | 0.0000 | 10/10 |
| full | XLM-R FT (our settings) vs RoBERTa (rekan) | 5613 | 93.10 | 89.23 | +3.87 | [+3.11, +4.65] | 0.0000 | 0.0000 | 10/10 |
| full | XLM-R FT (our settings) vs XLM-R (rekan) | 5613 | 93.10 | 91.85 | +1.26 | [+0.67, +1.85] | 0.0000 | 0.0000 | 10/10 |
| k2 | KAPALM (ours) vs DeBERTa (rekan) | 56116 | 26.29 | 32.20 | -5.91 | [-27.21, +15.39] | 0.5461 | 1.0000 | 3/10 |
| k2 | KAPALM (ours) vs IndoBERT (rekan) | 56116 | 26.29 | 33.16 | -6.86 | [-19.87, +6.15] | 0.2632 | 1.0000 | 4/10 |
| k2 | KAPALM (ours) vs RoBERTa (rekan) | 56116 | 26.29 | 34.17 | -7.88 | [-26.09, +10.32] | 0.3530 | 1.0000 | 3/10 |
| k2 | KAPALM (ours) vs XLM-R (rekan) | 56116 | 26.29 | 21.24 | +5.05 | [-10.93, +21.03] | 0.4927 | 1.0000 | 6/10 |
| k2 | KAPALM original vs DeBERTa (rekan) | 56116 | 24.99 | 32.20 | -7.21 | [-28.61, +14.19] | 0.4657 | 0.9313 | 3/10 |
| k2 | KAPALM original vs IndoBERT (rekan) | 56116 | 24.99 | 33.16 | -8.16 | [-21.67, +5.34] | 0.2047 | 0.8187 | 3/10 |
| k2 | KAPALM original vs RoBERTa (rekan) | 56116 | 24.99 | 34.17 | -9.18 | [-27.77, +9.41] | 0.2928 | 0.8785 | 3/10 |
| k2 | KAPALM original vs XLM-R (rekan) | 56116 | 24.99 | 21.24 | +3.75 | [-12.01, +19.52] | 0.6034 | 0.9313 | 5/10 |
| k2 | Text-only BERT vs DeBERTa (rekan) | 56116 | 39.57 | 32.20 | +7.37 | [-16.54, +31.29] | 0.5031 | 1.0000 | 5/10 |
| k2 | Text-only BERT vs IndoBERT (rekan) | 56116 | 39.57 | 33.16 | +6.42 | [-8.26, +21.10] | 0.3485 | 1.0000 | 8/10 |
| k2 | Text-only BERT vs RoBERTa (rekan) | 56116 | 39.57 | 34.17 | +5.40 | [-15.56, +26.35] | 0.5743 | 1.0000 | 5/10 |
| k2 | Text-only BERT vs XLM-R (rekan) | 56116 | 39.57 | 21.24 | +18.33 | [-4.81, +41.47] | 0.1067 | 0.4267 | 6/10 |
| k4 | KAPALM (ours) vs DeBERTa (rekan) | 56108 | 29.22 | 31.54 | -2.32 | [-23.26, +18.62] | 0.8076 | 1.0000 | 3/10 |
| k4 | KAPALM (ours) vs IndoBERT (rekan) | 56108 | 29.22 | 35.92 | -6.70 | [-17.57, +4.17] | 0.1969 | 0.7875 | 2/10 |
| k4 | KAPALM (ours) vs RoBERTa (rekan) | 56108 | 29.22 | 32.11 | -2.89 | [-23.40, +17.62] | 0.7573 | 1.0000 | 3/10 |
| k4 | KAPALM (ours) vs XLM-R (rekan) | 56108 | 29.22 | 23.50 | +5.72 | [-8.34, +19.78] | 0.3814 | 1.0000 | 6/10 |
| k4 | KAPALM original vs DeBERTa (rekan) | 56108 | 28.58 | 31.54 | -2.97 | [-24.55, +18.62] | 0.7630 | 1.0000 | 3/10 |
| k4 | KAPALM original vs IndoBERT (rekan) | 56108 | 28.58 | 35.92 | -7.34 | [-18.42, +3.74] | 0.1682 | 0.6727 | 2/10 |
| k4 | KAPALM original vs RoBERTa (rekan) | 56108 | 28.58 | 32.11 | -3.53 | [-24.31, +17.25] | 0.7094 | 1.0000 | 3/10 |
| k4 | KAPALM original vs XLM-R (rekan) | 56108 | 28.58 | 23.50 | +5.07 | [-9.52, +19.67] | 0.4519 | 1.0000 | 6/10 |
| k4 | Text-only BERT vs DeBERTa (rekan) | 56108 | 40.18 | 31.54 | +8.64 | [-14.97, +32.25] | 0.4292 | 1.0000 | 5/10 |
| k4 | Text-only BERT vs IndoBERT (rekan) | 56108 | 40.18 | 35.92 | +4.26 | [-9.64, +18.16] | 0.5054 | 1.0000 | 7/10 |
| k4 | Text-only BERT vs RoBERTa (rekan) | 56108 | 40.18 | 32.11 | +8.07 | [-14.28, +30.42] | 0.4350 | 1.0000 | 5/10 |
| k4 | Text-only BERT vs XLM-R (rekan) | 56108 | 40.18 | 23.50 | +16.68 | [-5.68, +39.03] | 0.1258 | 0.5031 | 6/10 |
| k8 | KAPALM (ours) vs DeBERTa (rekan) | 56092 | 30.39 | 31.63 | -1.25 | [-25.41, +22.91] | 0.9096 | 1.0000 | 4/10 |
| k8 | KAPALM (ours) vs IndoBERT (rekan) | 56092 | 30.39 | 42.49 | -12.11 | [-21.74, -2.48] | 0.0193 | 0.0771 | 2/10 |
| k8 | KAPALM (ours) vs RoBERTa (rekan) | 56092 | 30.39 | 34.10 | -3.72 | [-25.89, +18.45] | 0.7133 | 1.0000 | 3/10 |
| k8 | KAPALM (ours) vs XLM-R (rekan) | 56092 | 30.39 | 22.92 | +7.46 | [-11.75, +26.67] | 0.4024 | 1.0000 | 6/10 |
| k8 | KAPALM original vs DeBERTa (rekan) | 56092 | 29.49 | 31.63 | -2.14 | [-26.43, +22.15] | 0.8464 | 1.0000 | 4/10 |
| k8 | KAPALM original vs IndoBERT (rekan) | 56092 | 29.49 | 42.49 | -13.00 | [-23.11, -2.89] | 0.0174 | 0.0695 | 2/10 |
| k8 | KAPALM original vs RoBERTa (rekan) | 56092 | 29.49 | 34.10 | -4.61 | [-26.80, +17.58] | 0.6496 | 1.0000 | 3/10 |
| k8 | KAPALM original vs XLM-R (rekan) | 56092 | 29.49 | 22.92 | +6.57 | [-13.21, +26.35] | 0.4717 | 1.0000 | 5/10 |
| k8 | Text-only BERT vs DeBERTa (rekan) | 56092 | 41.50 | 31.63 | +9.87 | [-12.77, +32.51] | 0.3498 | 1.0000 | 5/10 |
| k8 | Text-only BERT vs IndoBERT (rekan) | 56092 | 41.50 | 42.49 | -0.99 | [-12.43, +10.46] | 0.8496 | 1.0000 | 5/10 |
| k8 | Text-only BERT vs RoBERTa (rekan) | 56092 | 41.50 | 34.10 | +7.40 | [-14.40, +29.20] | 0.4621 | 1.0000 | 5/10 |
| k8 | Text-only BERT vs XLM-R (rekan) | 56092 | 41.50 | 22.92 | +18.58 | [-4.53, +41.69] | 0.1023 | 0.4090 | 6/10 |
| k16 | KAPALM (ours) vs DeBERTa (rekan) | 56060 | 36.65 | 32.80 | +3.84 | [-15.45, +23.14] | 0.6629 | 1.0000 | 5/10 |
| k16 | KAPALM (ours) vs IndoBERT (rekan) | 56060 | 36.65 | 46.75 | -10.10 | [-18.69, -1.52] | 0.0260 | 0.1039 | 1/10 |
| k16 | KAPALM (ours) vs RoBERTa (rekan) | 56060 | 36.65 | 39.09 | -2.44 | [-18.30, +13.41] | 0.7354 | 1.0000 | 3/10 |
| k16 | KAPALM (ours) vs XLM-R (rekan) | 56060 | 36.65 | 27.01 | +9.63 | [-9.91, +29.18] | 0.2937 | 0.8810 | 6/10 |
| k16 | KAPALM original vs DeBERTa (rekan) | 56060 | 36.80 | 32.80 | +3.99 | [-15.26, +23.24] | 0.6500 | 1.0000 | 5/10 |
| k16 | KAPALM original vs IndoBERT (rekan) | 56060 | 36.80 | 46.75 | -9.95 | [-18.51, -1.40] | 0.0273 | 0.1091 | 1/10 |
| k16 | KAPALM original vs RoBERTa (rekan) | 56060 | 36.80 | 39.09 | -2.29 | [-18.33, +13.75] | 0.7537 | 1.0000 | 3/10 |
| k16 | KAPALM original vs XLM-R (rekan) | 56060 | 36.80 | 27.01 | +9.78 | [-9.71, +29.28] | 0.2856 | 0.8568 | 6/10 |
| k16 | Text-only BERT vs DeBERTa (rekan) | 56060 | 42.29 | 32.80 | +9.49 | [-11.89, +30.86] | 0.3415 | 0.8985 | 5/10 |
| k16 | Text-only BERT vs IndoBERT (rekan) | 56060 | 42.29 | 46.75 | -4.46 | [-13.62, +4.70] | 0.2995 | 0.8985 | 5/10 |
| k16 | Text-only BERT vs RoBERTa (rekan) | 56060 | 42.29 | 39.09 | +3.20 | [-15.49, +21.90] | 0.7074 | 0.8985 | 4/10 |
| k16 | Text-only BERT vs XLM-R (rekan) | 56060 | 42.29 | 27.01 | +15.28 | [-4.51, +35.07] | 0.1146 | 0.4585 | 6/10 |
| k100 | KAPALM (ours) vs DeBERTa (rekan) | 55724 | 59.99 | 58.53 | +1.46 | [-2.26, +5.19] | 0.3973 | 0.3973 | 5/10 |
| k100 | KAPALM (ours) vs IndoBERT (rekan) | 55724 | 59.99 | 67.15 | -7.15 | [-9.56, -4.75] | 0.0001 | 0.0003 | 0/10 |
| k100 | KAPALM (ours) vs RoBERTa (rekan) | 55724 | 59.99 | 51.31 | +8.69 | [+7.12, +10.25] | 0.0000 | 0.0000 | 10/10 |
| k100 | KAPALM (ours) vs XLM-R (rekan) | 55724 | 59.99 | 50.60 | +9.39 | [-0.87, +19.65] | 0.0684 | 0.1367 | 8/10 |
| k100 | KAPALM original vs DeBERTa (rekan) | 55724 | 60.07 | 58.53 | +1.54 | [-1.94, +5.02] | 0.3430 | 0.3430 | 6/10 |
| k100 | KAPALM original vs IndoBERT (rekan) | 55724 | 60.07 | 67.15 | -7.08 | [-9.39, -4.76] | 0.0001 | 0.0002 | 0/10 |
| k100 | KAPALM original vs RoBERTa (rekan) | 55724 | 60.07 | 51.31 | +8.76 | [+7.25, +10.28] | 0.0000 | 0.0000 | 10/10 |
| k100 | KAPALM original vs XLM-R (rekan) | 55724 | 60.07 | 50.60 | +9.47 | [-0.78, +19.72] | 0.0662 | 0.1324 | 8/10 |
| k100 | Text-only BERT vs DeBERTa (rekan) | 55724 | 60.53 | 58.53 | +2.00 | [-1.77, +5.77] | 0.2605 | 0.2605 | 6/10 |
| k100 | Text-only BERT vs IndoBERT (rekan) | 55724 | 60.53 | 67.15 | -6.62 | [-9.31, -3.92] | 0.0004 | 0.0011 | 0/10 |
| k100 | Text-only BERT vs RoBERTa (rekan) | 55724 | 60.53 | 51.31 | +9.23 | [+7.38, +11.08] | 0.0000 | 0.0000 | 10/10 |
| k100 | Text-only BERT vs XLM-R (rekan) | 55724 | 60.53 | 50.60 | +9.93 | [-0.60, +20.46] | 0.0617 | 0.1234 | 8/10 |

## politifact

| setting | comparison | n | mean A | mean B | diff | 95% CI | p | p (Holm) | A better seeds |
|---|---|---|---|---|---|---|---|---|---|
| full | KAPALM (ours) vs DeBERTa (rekan) | 2038 | 74.51 | 71.78 | +2.73 | [+1.07, +4.39] | 0.0004 | 0.0008 | 10/10 |
| full | KAPALM (ours) vs IndoBERT (rekan) | 2038 | 74.51 | 71.03 | +3.47 | [+1.74, +5.23] | 0.0002 | 0.0006 | 10/10 |
| full | KAPALM (ours) vs RoBERTa (rekan) | 2038 | 74.51 | 72.59 | +1.91 | [+0.23, +3.61] | 0.0248 | 0.0248 | 10/10 |
| full | KAPALM (ours) vs XLM-R (rekan) | 2038 | 74.51 | 70.94 | +3.57 | [+1.96, +5.20] | 0.0000 | 0.0000 | 10/10 |
| full | KAPALM + XLM-R FT (ours) vs DeBERTa (rekan) | 2038 | 75.28 | 71.78 | +3.50 | [+1.89, +5.10] | 0.0002 | 0.0004 | 10/10 |
| full | KAPALM + XLM-R FT (ours) vs IndoBERT (rekan) | 2038 | 75.28 | 71.03 | +4.25 | [+2.73, +5.73] | 0.0000 | 0.0000 | 10/10 |
| full | KAPALM + XLM-R FT (ours) vs RoBERTa (rekan) | 2038 | 75.28 | 72.59 | +2.69 | [+1.17, +4.21] | 0.0012 | 0.0012 | 10/10 |
| full | KAPALM + XLM-R FT (ours) vs XLM-R (rekan) | 2038 | 75.28 | 70.94 | +4.34 | [+2.83, +5.83] | 0.0000 | 0.0000 | 10/10 |
| full | KAPALM original vs DeBERTa (rekan) | 2038 | 74.54 | 71.78 | +2.76 | [+1.10, +4.48] | 0.0014 | 0.0028 | 10/10 |
| full | KAPALM original vs IndoBERT (rekan) | 2038 | 74.54 | 71.03 | +3.51 | [+1.79, +5.25] | 0.0000 | 0.0000 | 10/10 |
| full | KAPALM original vs RoBERTa (rekan) | 2038 | 74.54 | 72.59 | +1.95 | [+0.31, +3.63] | 0.0216 | 0.0216 | 10/10 |
| full | KAPALM original vs XLM-R (rekan) | 2038 | 74.54 | 70.94 | +3.60 | [+2.02, +5.20] | 0.0000 | 0.0000 | 10/10 |
| full | Text-only BERT vs DeBERTa (rekan) | 2038 | 74.20 | 71.78 | +2.42 | [+0.80, +4.07] | 0.0024 | 0.0048 | 10/10 |
| full | Text-only BERT vs IndoBERT (rekan) | 2038 | 74.20 | 71.03 | +3.17 | [+1.40, +4.98] | 0.0000 | 0.0000 | 10/10 |
| full | Text-only BERT vs RoBERTa (rekan) | 2038 | 74.20 | 72.59 | +1.60 | [-0.03, +3.31] | 0.0536 | 0.0536 | 10/10 |
| full | Text-only BERT vs XLM-R (rekan) | 2038 | 74.20 | 70.94 | +3.26 | [+1.61, +4.93] | 0.0002 | 0.0006 | 10/10 |
| full | XLM-R FT (our settings) vs DeBERTa (rekan) | 2038 | 74.93 | 71.78 | +3.15 | [+1.58, +4.75] | 0.0000 | 0.0000 | 10/10 |
| full | XLM-R FT (our settings) vs IndoBERT (rekan) | 2038 | 74.93 | 71.03 | +3.89 | [+2.36, +5.41] | 0.0000 | 0.0000 | 10/10 |
| full | XLM-R FT (our settings) vs RoBERTa (rekan) | 2038 | 74.93 | 72.59 | +2.33 | [+0.78, +3.89] | 0.0050 | 0.0050 | 9/10 |
| full | XLM-R FT (our settings) vs XLM-R (rekan) | 2038 | 74.93 | 70.94 | +3.99 | [+2.49, +5.52] | 0.0000 | 0.0000 | 10/10 |
| k2 | KAPALM (ours) vs DeBERTa (rekan) | 21134 | 30.17 | 49.44 | -19.27 | [-41.39, +2.85] | 0.0802 | 0.0802 | 2/10 |
| k2 | KAPALM (ours) vs IndoBERT (rekan) | 21134 | 30.17 | 54.34 | -24.17 | [-44.49, -3.85] | 0.0247 | 0.0742 | 2/10 |
| k2 | KAPALM (ours) vs RoBERTa (rekan) | 21134 | 30.17 | 57.63 | -27.46 | [-52.51, -2.41] | 0.0350 | 0.0742 | 2/10 |
| k2 | KAPALM (ours) vs XLM-R (rekan) | 21134 | 30.17 | 55.62 | -25.45 | [-43.50, -7.40] | 0.0110 | 0.0441 | 1/10 |
| k2 | KAPALM original vs DeBERTa (rekan) | 21134 | 26.87 | 49.44 | -22.57 | [-48.84, +3.69] | 0.0837 | 0.0837 | 2/10 |
| k2 | KAPALM original vs IndoBERT (rekan) | 21134 | 26.87 | 54.34 | -27.48 | [-48.49, -6.46] | 0.0160 | 0.0481 | 2/10 |
| k2 | KAPALM original vs RoBERTa (rekan) | 21134 | 26.87 | 57.63 | -30.77 | [-59.80, -1.73] | 0.0401 | 0.0802 | 2/10 |
| k2 | KAPALM original vs XLM-R (rekan) | 21134 | 26.87 | 55.62 | -28.76 | [-49.32, -8.19] | 0.0115 | 0.0460 | 1/10 |
| k2 | Text-only BERT vs DeBERTa (rekan) | 21134 | 54.25 | 49.44 | +4.81 | [-2.18, +11.79] | 0.1539 | 0.6158 | 6/10 |
| k2 | Text-only BERT vs IndoBERT (rekan) | 21134 | 54.25 | 54.34 | -0.10 | [-21.84, +21.65] | 0.9922 | 1.0000 | 7/10 |
| k2 | Text-only BERT vs RoBERTa (rekan) | 21134 | 54.25 | 57.63 | -3.39 | [-24.04, +17.27] | 0.7192 | 1.0000 | 5/10 |
| k2 | Text-only BERT vs XLM-R (rekan) | 21134 | 54.25 | 55.62 | -1.37 | [-27.77, +25.02] | 0.9088 | 1.0000 | 6/10 |
| k4 | KAPALM (ours) vs DeBERTa (rekan) | 21118 | 29.88 | 62.37 | -32.49 | [-50.62, -14.36] | 0.0029 | 0.0115 | 1/10 |
| k4 | KAPALM (ours) vs IndoBERT (rekan) | 21118 | 29.88 | 59.11 | -29.22 | [-48.39, -10.06] | 0.0073 | 0.0218 | 2/10 |
| k4 | KAPALM (ours) vs RoBERTa (rekan) | 21118 | 29.88 | 59.99 | -30.11 | [-51.41, -8.81] | 0.0109 | 0.0218 | 1/10 |
| k4 | KAPALM (ours) vs XLM-R (rekan) | 21118 | 29.88 | 59.21 | -29.32 | [-48.71, -9.93] | 0.0076 | 0.0218 | 2/10 |
| k4 | KAPALM original vs DeBERTa (rekan) | 21118 | 27.49 | 62.37 | -34.88 | [-51.04, -18.72] | 0.0009 | 0.0035 | 0/10 |
| k4 | KAPALM original vs IndoBERT (rekan) | 21118 | 27.49 | 59.11 | -31.62 | [-49.61, -13.62] | 0.0032 | 0.0055 | 1/10 |
| k4 | KAPALM original vs RoBERTa (rekan) | 21118 | 27.49 | 59.99 | -32.50 | [-50.36, -14.65] | 0.0026 | 0.0055 | 0/10 |
| k4 | KAPALM original vs XLM-R (rekan) | 21118 | 27.49 | 59.21 | -31.72 | [-48.20, -15.24] | 0.0018 | 0.0055 | 1/10 |
| k4 | Text-only BERT vs DeBERTa (rekan) | 21118 | 58.73 | 62.37 | -3.64 | [-12.20, +4.92] | 0.3612 | 1.0000 | 4/10 |
| k4 | Text-only BERT vs IndoBERT (rekan) | 21118 | 58.73 | 59.11 | -0.37 | [-15.73, +14.98] | 0.9574 | 1.0000 | 8/10 |
| k4 | Text-only BERT vs RoBERTa (rekan) | 21118 | 58.73 | 59.99 | -1.26 | [-19.83, +17.31] | 0.8814 | 1.0000 | 6/10 |
| k4 | Text-only BERT vs XLM-R (rekan) | 21118 | 58.73 | 59.21 | -0.47 | [-18.22, +17.27] | 0.9532 | 1.0000 | 5/10 |
| k8 | KAPALM (ours) vs DeBERTa (rekan) | 21086 | 40.30 | 67.16 | -26.86 | [-46.32, -7.40] | 0.0123 | 0.0490 | 1/10 |
| k8 | KAPALM (ours) vs IndoBERT (rekan) | 21086 | 40.30 | 56.45 | -16.16 | [-34.97, +2.66] | 0.0839 | 0.0839 | 3/10 |
| k8 | KAPALM (ours) vs RoBERTa (rekan) | 21086 | 40.30 | 64.00 | -23.70 | [-41.63, -5.77] | 0.0152 | 0.0490 | 2/10 |
| k8 | KAPALM (ours) vs XLM-R (rekan) | 21086 | 40.30 | 61.71 | -21.41 | [-37.43, -5.40] | 0.0144 | 0.0490 | 2/10 |
| k8 | KAPALM original vs DeBERTa (rekan) | 21086 | 42.78 | 67.16 | -24.38 | [-41.52, -7.24] | 0.0105 | 0.0406 | 1/10 |
| k8 | KAPALM original vs IndoBERT (rekan) | 21086 | 42.78 | 56.45 | -13.67 | [-30.28, +2.93] | 0.0954 | 0.0954 | 4/10 |
| k8 | KAPALM original vs RoBERTa (rekan) | 21086 | 42.78 | 64.00 | -21.22 | [-36.86, -5.58] | 0.0134 | 0.0406 | 2/10 |
| k8 | KAPALM original vs XLM-R (rekan) | 21086 | 42.78 | 61.71 | -18.93 | [-32.15, -5.72] | 0.0101 | 0.0406 | 3/10 |
| k8 | Text-only BERT vs DeBERTa (rekan) | 21086 | 59.14 | 67.16 | -8.02 | [-22.99, +6.96] | 0.2566 | 1.0000 | 5/10 |
| k8 | Text-only BERT vs IndoBERT (rekan) | 21086 | 59.14 | 56.45 | +2.69 | [-14.28, +19.67] | 0.7281 | 1.0000 | 6/10 |
| k8 | Text-only BERT vs RoBERTa (rekan) | 21086 | 59.14 | 64.00 | -4.86 | [-22.02, +12.31] | 0.5381 | 1.0000 | 6/10 |
| k8 | Text-only BERT vs XLM-R (rekan) | 21086 | 59.14 | 61.71 | -2.57 | [-20.61, +15.48] | 0.7549 | 1.0000 | 6/10 |
| k16 | KAPALM (ours) vs DeBERTa (rekan) | 21022 | 42.56 | 67.24 | -24.69 | [-44.12, -5.25] | 0.0184 | 0.0367 | 2/10 |
| k16 | KAPALM (ours) vs IndoBERT (rekan) | 21022 | 42.56 | 58.29 | -15.74 | [-35.00, +3.53] | 0.0977 | 0.0977 | 4/10 |
| k16 | KAPALM (ours) vs RoBERTa (rekan) | 21022 | 42.56 | 65.40 | -22.84 | [-39.14, -6.54] | 0.0114 | 0.0341 | 1/10 |
| k16 | KAPALM (ours) vs XLM-R (rekan) | 21022 | 42.56 | 68.68 | -26.13 | [-43.76, -8.49] | 0.0085 | 0.0340 | 0/10 |
| k16 | KAPALM original vs DeBERTa (rekan) | 21022 | 48.95 | 67.24 | -18.30 | [-38.03, +1.44] | 0.0654 | 0.1695 | 2/10 |
| k16 | KAPALM original vs IndoBERT (rekan) | 21022 | 48.95 | 58.29 | -9.35 | [-28.73, +10.03] | 0.3036 | 0.3036 | 5/10 |
| k16 | KAPALM original vs RoBERTa (rekan) | 21022 | 48.95 | 65.40 | -16.45 | [-33.46, +0.56] | 0.0565 | 0.1695 | 3/10 |
| k16 | KAPALM original vs XLM-R (rekan) | 21022 | 48.95 | 68.68 | -19.74 | [-38.11, -1.36] | 0.0380 | 0.1520 | 2/10 |
| k16 | Text-only BERT vs DeBERTa (rekan) | 21022 | 58.53 | 67.24 | -8.71 | [-23.47, +6.05] | 0.2146 | 0.6127 | 2/10 |
| k16 | Text-only BERT vs IndoBERT (rekan) | 21022 | 58.53 | 58.29 | +0.24 | [-15.47, +15.95] | 0.9733 | 0.9733 | 6/10 |
| k16 | Text-only BERT vs RoBERTa (rekan) | 21022 | 58.53 | 65.40 | -6.86 | [-18.20, +4.48] | 0.2042 | 0.6127 | 5/10 |
| k16 | Text-only BERT vs XLM-R (rekan) | 21022 | 58.53 | 68.68 | -10.15 | [-24.24, +3.94] | 0.1377 | 0.5509 | 4/10 |
| k100 | KAPALM (ours) vs DeBERTa (rekan) | 20357 | 68.79 | 71.64 | -2.85 | [-5.19, -0.51] | 0.0223 | 0.0891 | 1/10 |
| k100 | KAPALM (ours) vs IndoBERT (rekan) | 20357 | 68.79 | 67.22 | +1.58 | [-0.17, +3.33] | 0.0720 | 0.2159 | 8/10 |
| k100 | KAPALM (ours) vs RoBERTa (rekan) | 20357 | 68.79 | 68.52 | +0.28 | [-1.55, +2.10] | 0.7405 | 1.0000 | 5/10 |
| k100 | KAPALM (ours) vs XLM-R (rekan) | 20357 | 68.79 | 67.85 | +0.94 | [-2.11, +4.00] | 0.5018 | 1.0000 | 7/10 |
| k100 | KAPALM original vs DeBERTa (rekan) | 20357 | 69.05 | 71.64 | -2.59 | [-4.79, -0.39] | 0.0260 | 0.1040 | 1/10 |
| k100 | KAPALM original vs IndoBERT (rekan) | 20357 | 69.05 | 67.22 | +1.84 | [+0.03, +3.65] | 0.0474 | 0.1423 | 8/10 |
| k100 | KAPALM original vs RoBERTa (rekan) | 20357 | 69.05 | 68.52 | +0.54 | [-1.10, +2.17] | 0.4765 | 0.7804 | 5/10 |
| k100 | KAPALM original vs XLM-R (rekan) | 20357 | 69.05 | 67.85 | +1.20 | [-1.81, +4.22] | 0.3902 | 0.7804 | 7/10 |
| k100 | Text-only BERT vs DeBERTa (rekan) | 20357 | 68.65 | 71.64 | -3.00 | [-4.30, -1.69] | 0.0006 | 0.0023 | 1/10 |
| k100 | Text-only BERT vs IndoBERT (rekan) | 20357 | 68.65 | 67.22 | +1.43 | [-0.42, +3.28] | 0.1146 | 0.3438 | 7/10 |
| k100 | Text-only BERT vs RoBERTa (rekan) | 20357 | 68.65 | 68.52 | +0.13 | [-1.31, +1.57] | 0.8446 | 0.9944 | 6/10 |
| k100 | Text-only BERT vs XLM-R (rekan) | 20357 | 68.65 | 67.85 | +0.80 | [-1.75, +3.34] | 0.4972 | 0.9944 | 5/10 |
