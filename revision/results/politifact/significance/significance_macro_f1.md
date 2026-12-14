## Macro-F1

### Full-scale

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_wo_in | 3 | 71.96 ± 0.42 | 72.11 ± 0.00 |
| text_only | 10 | 71.23 ± 1.16 | 71.27 ± 0.91 |
| ours_top20_legacy_main | 3 | 71.22 ± 0.72 | 71.41 ± 0.00 |
| ours_top20_first_degree_main | 10 | 71.14 ± 1.09 | 71.27 ± 0.82 |
| ours_top20_first_degree_main_wo_gp | 3 | 71.13 ± 0.74 | 71.53 ± 0.00 |
| original_first_degree_main | 10 | 71.13 ± 0.88 | 71.24 ± 0.58 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main vs original_first_degree_main | +0.01 | [-0.63, +0.71] | hierarchical_bootstrap | 0.9720 | 1.0000 | 0.9657 | 1.0000 | 4/10 | 0/10 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_gp | +0.13 | [-0.15, +0.40] | hierarchical_bootstrap | 0.3286 | 1.0000 | 0.1384 | 0.2500 | 3/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_in | -0.70 | [-1.90, +0.57] | hierarchical_bootstrap | 0.2670 | 1.0000 | 0.1027 | 0.2500 | 0/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_legacy_main | +0.05 | [-0.24, +0.34] | hierarchical_bootstrap | 0.7332 | 1.0000 | 0.6034 | 0.7500 | 2/3 | 0/3 |
| ours_top20_first_degree_main vs text_only | -0.09 | [-0.88, +0.67] | hierarchical_bootstrap | 0.8108 | 1.0000 | 0.5660 | 0.6250 | 4/10 | 0/10 |

### k2-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k2 | 10 | 39.49 ± 6.80 | 39.18 ± 5.17 |
| text_only_k2 | 10 | 39.33 ± 5.68 | 38.14 ± 3.43 |
| original_first_degree_main_k2 | 10 | 38.86 ± 5.94 | 38.60 ± 4.33 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k2 vs original_first_degree_main_k2 | +0.63 | [-3.41, +4.68] | paired_t | 0.7322 | 1.0000 | 0.7322 | 0.8438 | 3/10 | 5/10 |
| ours_top20_first_degree_main_k2 vs text_only_k2 | +0.16 | [-6.69, +7.01] | paired_t | 0.9587 | 1.0000 | 0.9587 | 1.0000 | 5/10 | 7/10 |

### k4-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k4 | 10 | 40.73 ± 7.06 | 39.96 ± 5.73 |
| text_only_k4 | 10 | 40.50 ± 7.59 | 39.16 ± 5.49 |
| original_first_degree_main_k4 | 10 | 40.21 ± 6.49 | 39.30 ± 3.97 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k4 vs original_first_degree_main_k4 | +0.52 | [-2.89, +3.92] | paired_t | 0.7385 | 1.0000 | 0.7385 | 0.8438 | 5/10 | 4/10 |
| ours_top20_first_degree_main_k4 vs text_only_k4 | +0.23 | [-8.18, +8.64] | paired_t | 0.9530 | 1.0000 | 0.9530 | 0.9219 | 4/10 | 9/10 |

### k8-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k8 | 10 | 43.48 ± 6.22 | 42.52 ± 2.92 |
| ours_top20_first_degree_main_k8 | 10 | 42.69 ± 7.57 | 42.25 ± 4.92 |
| text_only_k8 | 10 | 42.01 ± 8.35 | 41.51 ± 7.48 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k8 vs original_first_degree_main_k8 | -0.78 | [-4.57, +3.00] | paired_t | 0.6506 | 1.0000 | 0.6506 | 0.5566 | 4/10 | 6/10 |
| ours_top20_first_degree_main_k8 vs text_only_k8 | +0.68 | [-7.26, +8.62] | paired_t | 0.8505 | 1.0000 | 0.8505 | 1.0000 | 5/10 | 10/10 |

### k16-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k16 | 10 | 45.30 ± 6.47 | 45.49 ± 5.32 |
| ours_top20_first_degree_main_k16 | 10 | 45.30 ± 7.26 | 45.12 ± 5.71 |
| text_only_k16 | 10 | 43.53 ± 7.69 | 43.48 ± 6.82 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k16 vs original_first_degree_main_k16 | -0.01 | [-3.74, +3.73] | paired_t | 0.9973 | 1.0000 | 0.9973 | 0.9102 | 3/10 | 5/10 |
| ours_top20_first_degree_main_k16 vs text_only_k16 | +1.76 | [-5.01, +8.53] | paired_t | 0.5705 | 1.0000 | 0.5705 | 0.7695 | 6/10 | 10/10 |

### k100-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| text_only_k100 | 10 | 64.17 ± 5.33 | 65.39 ± 2.58 |
| original_first_degree_main_k100 | 10 | 63.49 ± 7.07 | 65.50 ± 1.32 |
| ours_top20_first_degree_main_k100 | 10 | 62.11 ± 9.81 | 64.76 ± 3.36 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k100 vs original_first_degree_main_k100 | -1.38 | [-3.59, +0.84] | paired_t | 0.1928 | 0.3856 | 0.1928 | 0.5566 | 4/10 | 6/10 |
| ours_top20_first_degree_main_k100 vs text_only_k100 | -2.05 | [-8.91, +4.81] | paired_t | 0.5154 | 0.5154 | 0.5154 | 0.4316 | 5/10 | 6/10 |

