## Accuracy

### Full-scale

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_wo_in | 3 | 72.26 ± 0.25 | 72.35 ± 0.00 |
| ours_top20_legacy_main | 3 | 71.80 ± 0.78 | 72.02 ± 0.00 |
| original_first_degree_main | 10 | 71.73 ± 0.81 | 71.85 ± 0.56 |
| ours_top20_first_degree_main | 10 | 71.71 ± 0.97 | 71.83 ± 0.73 |
| ours_top20_first_degree_main_wo_gp | 3 | 71.71 ± 0.79 | 72.12 ± 0.00 |
| text_only | 10 | 71.71 ± 1.03 | 71.69 ± 0.79 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main vs original_first_degree_main | -0.02 | [-0.61, +0.63] | hierarchical_bootstrap | 0.9306 | 1.0000 | 0.9125 | 0.4707 | 4/10 | 0/10 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_gp | +0.16 | [-0.09, +0.43] | hierarchical_bootstrap | 0.2342 | 1.0000 | 0.0634 | 0.2500 | 3/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_in | -0.39 | [-1.62, +0.95] | hierarchical_bootstrap | 0.5452 | 1.0000 | 0.3627 | 0.5000 | 1/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_legacy_main | +0.06 | [-0.20, +0.33] | hierarchical_bootstrap | 0.6600 | 1.0000 | 0.4226 | 1.0000 | 1/3 | 0/3 |
| ours_top20_first_degree_main vs text_only | +0.00 | [-0.76, +0.75] | hierarchical_bootstrap | 0.9786 | 1.0000 | 0.9781 | 0.8262 | 6/10 | 0/10 |

### k2-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| text_only_k2 | 10 | 52.55 ± 4.51 | 53.20 ± 3.53 |
| ours_top20_first_degree_main_k2 | 10 | 47.98 ± 4.08 | 47.47 ± 3.09 |
| original_first_degree_main_k2 | 10 | 47.86 ± 3.31 | 47.33 ± 1.75 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k2 vs original_first_degree_main_k2 | +0.12 | [-1.95, +2.18] | paired_t | 0.9021 | 0.9021 | 0.9021 | 0.7422 | 3/10 | 5/10 |
| ours_top20_first_degree_main_k2 vs text_only_k2 | -4.58 | [-8.33, -0.82] | paired_t | 0.0222 | 0.0445 | 0.0222 | 0.0371 | 2/10 | 7/10 |

### k4-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| text_only_k4 | 10 | 53.35 ± 4.35 | 54.21 ± 2.85 |
| ours_top20_first_degree_main_k4 | 10 | 48.59 ± 3.76 | 48.18 ± 2.80 |
| original_first_degree_main_k4 | 10 | 48.00 ± 4.01 | 47.50 ± 3.00 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k4 vs original_first_degree_main_k4 | +0.58 | [-0.63, +1.79] | paired_t | 0.3036 | 0.3036 | 0.3036 | 0.6875 | 4/10 | 4/10 |
| ours_top20_first_degree_main_k4 vs text_only_k4 | -4.77 | [-8.26, -1.28] | paired_t | 0.0129 | 0.0257 | 0.0129 | 0.0273 | 2/10 | 9/10 |

### k8-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| text_only_k8 | 10 | 54.02 ± 3.74 | 55.09 ± 0.91 |
| original_first_degree_main_k8 | 10 | 50.14 ± 4.51 | 49.49 ± 3.18 |
| ours_top20_first_degree_main_k8 | 10 | 49.91 ± 4.22 | 49.63 ± 3.01 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k8 vs original_first_degree_main_k8 | -0.23 | [-1.29, +0.83] | paired_t | 0.6353 | 0.6353 | 0.6353 | 0.6250 | 4/10 | 6/10 |
| ours_top20_first_degree_main_k8 vs text_only_k8 | -4.10 | [-7.27, -0.94] | paired_t | 0.0167 | 0.0334 | 0.0167 | 0.0273 | 3/10 | 10/10 |

### k16-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| text_only_k16 | 10 | 53.48 ± 3.63 | 54.43 ± 0.98 |
| original_first_degree_main_k16 | 10 | 51.85 ± 4.55 | 51.78 ± 3.88 |
| ours_top20_first_degree_main_k16 | 10 | 50.78 ± 4.65 | 50.41 ± 3.89 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k16 vs original_first_degree_main_k16 | -1.07 | [-2.92, +0.77] | paired_t | 0.2216 | 0.2679 | 0.2216 | 0.3594 | 3/10 | 5/10 |
| ours_top20_first_degree_main_k16 vs text_only_k16 | -2.70 | [-6.42, +1.01] | paired_t | 0.1339 | 0.2679 | 0.1339 | 0.2324 | 5/10 | 10/10 |

### k100-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k100 | 10 | 65.26 ± 2.92 | 65.99 ± 0.88 |
| text_only_k100 | 10 | 65.14 ± 3.41 | 65.79 ± 1.98 |
| ours_top20_first_degree_main_k100 | 10 | 64.79 ± 3.66 | 65.59 ± 1.79 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k100 vs original_first_degree_main_k100 | -0.47 | [-1.24, +0.30] | paired_t | 0.2044 | 0.4088 | 0.2044 | 0.6250 | 4/10 | 6/10 |
| ours_top20_first_degree_main_k100 vs text_only_k100 | -0.35 | [-3.08, +2.39] | paired_t | 0.7811 | 0.7811 | 0.7811 | 0.5566 | 5/10 | 6/10 |

