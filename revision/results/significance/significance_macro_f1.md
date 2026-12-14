## Macro-F1

### Full-scale

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| text_only | 10 | 92.60 ± 0.22 | 92.61 ± 0.13 |
| original_first_degree_main | 10 | 92.44 ± 0.15 | 92.46 ± 0.09 |
| ours_top20_first_degree_main | 10 | 92.41 ± 0.23 | 92.41 ± 0.19 |
| ours_top20_legacy_main | 3 | 92.41 ± 0.06 | 92.41 ± 0.00 |
| ours_top20_first_degree_main_wo_in | 3 | 92.30 ± 0.08 | 92.30 ± 0.00 |
| ours_top20_first_degree_main_wo_gp | 3 | 92.28 ± 0.42 | 92.30 ± 0.00 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main vs original_first_degree_main | -0.03 | [-0.23, +0.17] | hierarchical_bootstrap | 0.7398 | 1.0000 | 0.5305 | 0.4316 | 4/10 | 0/10 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_gp | +0.01 | [-0.43, +0.46] | hierarchical_bootstrap | 0.9682 | 1.0000 | 0.9567 | 1.0000 | 1/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_in | -0.01 | [-0.42, +0.41] | hierarchical_bootstrap | 0.9670 | 1.0000 | 0.6628 | 1.0000 | 2/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_legacy_main | -0.12 | [-0.43, +0.18] | hierarchical_bootstrap | 0.4144 | 1.0000 | 0.0323 | 0.2500 | 0/3 | 0/3 |
| ours_top20_first_degree_main vs text_only | -0.19 | [-0.49, +0.10] | hierarchical_bootstrap | 0.1926 | 0.9630 | 0.0507 | 0.0273 | 3/10 | 1/10 |

### k2-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k2 | 10 | 48.40 ± 3.81 | 48.22 ± 2.49 |
| original_first_degree_main_k2 | 10 | 46.70 ± 5.79 | 47.10 ± 3.35 |
| text_only_k2 | 10 | 40.78 ± 7.94 | 40.91 ± 6.54 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k2 vs original_first_degree_main_k2 | +1.69 | [-1.18, +4.57] | paired_t | 0.2155 | 0.2155 | 0.2155 | 0.1602 | 7/10 | 8/10 |
| ours_top20_first_degree_main_k2 vs text_only_k2 | +7.62 | [+0.95, +14.29] | paired_t | 0.0295 | 0.0590 | 0.0295 | 0.0488 | 7/10 | 10/10 |

### k4-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k4 | 10 | 49.26 ± 4.14 | 49.10 ± 2.70 |
| original_first_degree_main_k4 | 10 | 47.50 ± 6.19 | 48.09 ± 3.94 |
| text_only_k4 | 10 | 43.06 ± 9.07 | 43.39 ± 7.43 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k4 vs original_first_degree_main_k4 | +1.76 | [-1.39, +4.91] | paired_t | 0.2386 | 0.2386 | 0.2386 | 0.1602 | 7/10 | 7/10 |
| ours_top20_first_degree_main_k4 vs text_only_k4 | +6.20 | [-0.72, +13.12] | paired_t | 0.0734 | 0.1468 | 0.0734 | 0.1309 | 6/10 | 10/10 |

### k8-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k8 | 10 | 49.44 ± 5.41 | 50.01 ± 4.02 |
| original_first_degree_main_k8 | 10 | 48.88 ± 6.50 | 49.82 ± 4.17 |
| text_only_k8 | 10 | 42.31 ± 8.12 | 42.44 ± 6.09 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k8 vs original_first_degree_main_k8 | +0.56 | [-0.59, +1.70] | paired_t | 0.2992 | 0.2992 | 0.2992 | 0.5566 | 6/10 | 8/10 |
| ours_top20_first_degree_main_k8 vs text_only_k8 | +7.12 | [-1.21, +15.46] | paired_t | 0.0852 | 0.1705 | 0.0852 | 0.0840 | 7/10 | 10/10 |

### k16-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k16 | 10 | 52.58 ± 4.26 | 52.42 ± 2.80 |
| original_first_degree_main_k16 | 10 | 52.33 ± 4.56 | 52.08 ± 3.52 |
| text_only_k16 | 10 | 43.08 ± 8.23 | 42.90 ± 6.08 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k16 vs original_first_degree_main_k16 | +0.25 | [-0.54, +1.05] | paired_t | 0.4901 | 0.4901 | 0.4901 | 0.7695 | 5/10 | 8/10 |
| ours_top20_first_degree_main_k16 vs text_only_k16 | +9.50 | [+2.28, +16.73] | paired_t | 0.0155 | 0.0310 | 0.0155 | 0.0273 | 8/10 | 10/10 |

### k100-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| text_only_k100 | 10 | 67.81 ± 2.43 | 67.93 ± 1.81 |
| ours_top20_first_degree_main_k100 | 10 | 67.47 ± 2.85 | 67.76 ± 2.24 |
| original_first_degree_main_k100 | 10 | 67.25 ± 2.61 | 67.45 ± 1.94 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k100 vs original_first_degree_main_k100 | +0.22 | [-0.30, +0.73] | paired_t | 0.3596 | 0.6168 | 0.3596 | 0.3223 | 6/10 | 9/10 |
| ours_top20_first_degree_main_k100 vs text_only_k100 | -0.35 | [-1.07, +0.38] | paired_t | 0.3084 | 0.6168 | 0.3084 | 0.3750 | 4/10 | 9/10 |

