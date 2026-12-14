## Macro-F1

### Full-scale

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main | 10 | 76.17 ± 1.12 | 76.09 ± 0.91 |
| ours_top20_legacy_main | 3 | 76.06 ± 1.72 | 75.50 ± 0.00 |
| ours_top20_first_degree_main_wo_gp | 3 | 75.57 ± 2.17 | 75.25 ± 0.00 |
| ours_top20_first_degree_main | 10 | 75.45 ± 0.91 | 75.38 ± 0.53 |
| text_only | 10 | 75.35 ± 0.96 | 75.22 ± 0.69 |
| ours_top20_first_degree_main_wo_in | 3 | 74.55 ± 0.51 | 74.34 ± 0.00 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main vs original_first_degree_main | -0.72 | [-1.72, +0.18] | hierarchical_bootstrap | 0.1162 | 0.5810 | 0.0699 | 0.0645 | 3/10 | 2/10 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_gp | -0.28 | [-2.69, +1.63] | hierarchical_bootstrap | 0.8176 | 1.0000 | 0.8375 | 1.0000 | 2/3 | 1/3 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_in | +0.74 | [-0.63, +2.20] | hierarchical_bootstrap | 0.2962 | 1.0000 | 0.2589 | 0.2500 | 3/3 | 1/3 |
| ours_top20_first_degree_main vs ours_top20_legacy_main | -0.77 | [-2.91, +0.95] | hierarchical_bootstrap | 0.4468 | 1.0000 | 0.5202 | 1.0000 | 2/3 | 1/3 |
| ours_top20_first_degree_main vs text_only | +0.10 | [-1.07, +1.19] | hierarchical_bootstrap | 0.8250 | 1.0000 | 0.8331 | 0.4316 | 8/10 | 2/10 |

### k2-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k2 | 10 | 42.67 ± 12.29 | 44.24 ± 9.19 |
| ours_top20_first_degree_main_k2 | 10 | 41.57 ± 12.41 | 42.85 ± 9.57 |
| text_only_k2 | 10 | 31.08 ± 9.90 | 30.76 ± 7.98 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k2 vs original_first_degree_main_k2 | -1.10 | [-5.54, +3.35] | paired_t | 0.5897 | 0.5897 | 0.5897 | 0.6953 | 7/10 | 8/10 |
| ours_top20_first_degree_main_k2 vs text_only_k2 | +10.48 | [-2.81, +23.78] | paired_t | 0.1080 | 0.2160 | 0.1080 | 0.1055 | 7/10 | 9/10 |

### k4-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k4 | 10 | 45.03 ± 9.53 | 47.48 ± 2.95 |
| original_first_degree_main_k4 | 10 | 43.72 ± 9.50 | 45.94 ± 4.03 |
| text_only_k4 | 10 | 31.09 ± 9.10 | 30.46 ± 6.03 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k4 vs original_first_degree_main_k4 | +1.31 | [-0.34, +2.96] | paired_t | 0.1069 | 0.1069 | 0.1069 | 0.0840 | 8/10 | 8/10 |
| ours_top20_first_degree_main_k4 vs text_only_k4 | +13.94 | [+4.08, +23.79] | paired_t | 0.0108 | 0.0217 | 0.0108 | 0.0195 | 9/10 | 9/10 |

### k8-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k8 | 10 | 39.59 ± 9.88 | 40.55 ± 6.74 |
| ours_top20_first_degree_main_k8 | 10 | 38.23 ± 10.76 | 38.85 ± 8.23 |
| text_only_k8 | 10 | 30.52 ± 9.50 | 29.67 ± 6.36 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k8 vs original_first_degree_main_k8 | -1.36 | [-6.66, +3.93] | paired_t | 0.5744 | 0.5744 | 0.5744 | 0.9219 | 5/10 | 9/10 |
| ours_top20_first_degree_main_k8 vs text_only_k8 | +7.71 | [-3.37, +18.78] | paired_t | 0.1499 | 0.2997 | 0.1499 | 0.1602 | 7/10 | 9/10 |

### k16-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k16 | 10 | 40.49 ± 12.80 | 41.47 ± 10.21 |
| ours_top20_first_degree_main_k16 | 10 | 40.32 ± 11.69 | 41.29 ± 8.66 |
| text_only_k16 | 10 | 30.72 ± 10.85 | 30.01 ± 8.67 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k16 vs original_first_degree_main_k16 | -0.17 | [-4.43, +4.09] | paired_t | 0.9299 | 0.9299 | 0.9299 | 0.8457 | 5/10 | 9/10 |
| ours_top20_first_degree_main_k16 vs text_only_k16 | +9.61 | [-1.97, +21.18] | paired_t | 0.0932 | 0.1865 | 0.0932 | 0.0840 | 8/10 | 10/10 |

### k100-shot

| System | Seeds | Macro-F1 mean ± std | Macro-F1 trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k100 | 10 | 52.10 ± 11.90 | 53.61 ± 9.17 |
| ours_top20_first_degree_main_k100 | 10 | 51.45 ± 11.76 | 52.44 ± 9.93 |
| text_only_k100 | 10 | 49.74 ± 16.63 | 51.94 ± 12.97 |

| Comparison | ΔMacro-F1 (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k100 vs original_first_degree_main_k100 | -0.66 | [-2.39, +1.07] | paired_t | 0.4125 | 0.8249 | 0.4125 | 0.3750 | 3/10 | 9/10 |
| ours_top20_first_degree_main_k100 vs text_only_k100 | +1.71 | [-11.17, +14.59] | paired_t | 0.7704 | 0.8249 | 0.7704 | 0.9219 | 5/10 | 9/10 |

