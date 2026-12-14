## F1 (fake)

### Full-scale

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only | 10 | 90.16 ± 0.27 | 90.16 ± 0.17 |
| original_first_degree_main | 10 | 89.93 ± 0.19 | 89.94 ± 0.14 |
| ours_top20_legacy_main | 3 | 89.89 ± 0.07 | 89.92 ± 0.00 |
| ours_top20_first_degree_main | 10 | 89.88 ± 0.29 | 89.88 ± 0.24 |
| ours_top20_first_degree_main_wo_in | 3 | 89.72 ± 0.12 | 89.71 ± 0.00 |
| ours_top20_first_degree_main_wo_gp | 3 | 89.68 ± 0.59 | 89.75 ± 0.00 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main vs original_first_degree_main | -0.04 | [-0.31, +0.22] | hierarchical_bootstrap | 0.7066 | 1.0000 | 0.4716 | 0.4922 | 4/10 | 0/10 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_gp | +0.06 | [-0.54, +0.69] | hierarchical_bootstrap | 0.8530 | 1.0000 | 0.8496 | 1.0000 | 1/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_in | +0.02 | [-0.52, +0.59] | hierarchical_bootstrap | 0.9172 | 1.0000 | 0.5135 | 0.5000 | 2/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_legacy_main | -0.15 | [-0.56, +0.27] | hierarchical_bootstrap | 0.4666 | 1.0000 | 0.1361 | 0.2500 | 0/3 | 0/3 |
| ours_top20_first_degree_main vs text_only | -0.28 | [-0.68, +0.11] | hierarchical_bootstrap | 0.1642 | 0.8210 | 0.0372 | 0.0195 | 2/10 | 1/10 |

### k2-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k2 | 10 | 39.57 ± 13.60 | 41.77 ± 8.72 |
| ours_top20_first_degree_main_k2 | 10 | 26.29 ± 14.21 | 26.10 ± 10.84 |
| original_first_degree_main_k2 | 10 | 24.99 ± 15.28 | 24.36 ± 12.29 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k2 vs original_first_degree_main_k2 | +1.30 | [-0.34, +2.94] | paired_t | 0.1062 | 0.1530 | 0.1062 | 0.1934 | 6/10 | 8/10 |
| ours_top20_first_degree_main_k2 vs text_only_k2 | -13.28 | [-28.30, +1.74] | paired_t | 0.0765 | 0.1530 | 0.0765 | 0.1055 | 2/10 | 10/10 |

### k4-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k4 | 10 | 40.18 ± 13.19 | 42.56 ± 7.30 |
| ours_top20_first_degree_main_k4 | 10 | 29.22 ± 13.42 | 29.36 ± 10.45 |
| original_first_degree_main_k4 | 10 | 28.58 ± 13.15 | 28.47 ± 9.99 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k4 vs original_first_degree_main_k4 | +0.65 | [-1.24, +2.53] | paired_t | 0.4580 | 0.4580 | 0.4580 | 0.6250 | 6/10 | 7/10 |
| ours_top20_first_degree_main_k4 vs text_only_k4 | -10.96 | [-25.41, +3.49] | paired_t | 0.1204 | 0.2409 | 0.1204 | 0.1309 | 2/10 | 10/10 |

### k8-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k8 | 10 | 41.50 ± 11.13 | 43.43 ± 6.11 |
| ours_top20_first_degree_main_k8 | 10 | 30.39 ± 14.09 | 31.40 ± 9.85 |
| original_first_degree_main_k8 | 10 | 29.49 ± 14.38 | 30.40 ± 10.03 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k8 vs original_first_degree_main_k8 | +0.89 | [-0.40, +2.18] | paired_t | 0.1518 | 0.1518 | 0.1518 | 0.2324 | 6/10 | 8/10 |
| ours_top20_first_degree_main_k8 vs text_only_k8 | -11.12 | [-22.25, +0.01] | paired_t | 0.0502 | 0.1005 | 0.0502 | 0.0840 | 2/10 | 10/10 |

### k16-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k16 | 10 | 42.29 ± 9.25 | 43.79 ± 5.57 |
| original_first_degree_main_k16 | 10 | 36.80 ± 11.70 | 38.20 ± 8.63 |
| ours_top20_first_degree_main_k16 | 10 | 36.65 ± 11.68 | 38.10 ± 8.22 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k16 vs original_first_degree_main_k16 | -0.15 | [-0.78, +0.49] | paired_t | 0.6077 | 0.6077 | 0.6077 | 0.5566 | 4/10 | 8/10 |
| ours_top20_first_degree_main_k16 vs text_only_k16 | -5.65 | [-15.12, +3.82] | paired_t | 0.2104 | 0.4208 | 0.2104 | 0.1309 | 2/10 | 10/10 |

### k100-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k100 | 10 | 60.53 ± 1.63 | 60.42 ± 1.37 |
| original_first_degree_main_k100 | 10 | 60.07 ± 1.32 | 60.16 ± 0.86 |
| ours_top20_first_degree_main_k100 | 10 | 59.99 ± 1.44 | 59.99 ± 1.12 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k100 vs original_first_degree_main_k100 | -0.08 | [-0.65, +0.49] | paired_t | 0.7634 | 0.7634 | 0.7634 | 1.0000 | 6/10 | 9/10 |
| ours_top20_first_degree_main_k100 vs text_only_k100 | -0.54 | [-1.41, +0.34] | paired_t | 0.1969 | 0.3938 | 0.1969 | 0.2324 | 4/10 | 9/10 |

