## F1 (fake)

### Full-scale

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| ours_top20_legacy_main | 3 | 75.32 ± 0.89 | 75.60 ± 0.00 |
| original_first_degree_main | 10 | 75.29 ± 0.70 | 75.31 ± 0.57 |
| ours_top20_first_degree_main_wo_gp | 3 | 75.20 ± 0.89 | 75.62 ± 0.00 |
| ours_top20_first_degree_main | 10 | 75.17 ± 0.72 | 75.20 ± 0.58 |
| text_only | 10 | 74.87 ± 0.79 | 74.74 ± 0.47 |
| ours_top20_first_degree_main_wo_in | 3 | 74.77 ± 0.40 | 74.71 ± 0.00 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main vs original_first_degree_main | -0.12 | [-0.59, +0.41] | hierarchical_bootstrap | 0.6178 | 1.0000 | 0.4388 | 0.3750 | 4/10 | 0/10 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_gp | +0.22 | [-0.00, +0.47] | hierarchical_bootstrap | 0.0522 | 0.2610 | 0.0428 | 0.2500 | 3/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_in | +0.66 | [-0.83, +2.19] | hierarchical_bootstrap | 0.3752 | 1.0000 | 0.4372 | 0.5000 | 2/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_legacy_main | +0.11 | [-0.12, +0.35] | hierarchical_bootstrap | 0.3602 | 1.0000 | 0.2343 | 0.5000 | 2/3 | 0/3 |
| ours_top20_first_degree_main vs text_only | +0.30 | [-0.43, +1.06] | hierarchical_bootstrap | 0.4124 | 1.0000 | 0.2035 | 0.2754 | 6/10 | 0/10 |

### k2-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k2 | 10 | 54.25 ± 24.91 | 57.34 ± 20.78 |
| ours_top20_first_degree_main_k2 | 10 | 30.17 ± 26.77 | 28.77 ± 21.85 |
| original_first_degree_main_k2 | 10 | 26.87 ± 25.19 | 24.64 ± 19.26 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k2 vs original_first_degree_main_k2 | +3.30 | [-10.54, +17.14] | paired_t | 0.6029 | 0.6029 | 0.6029 | 0.8438 | 4/10 | 5/10 |
| ours_top20_first_degree_main_k2 vs text_only_k2 | -24.08 | [-47.00, -1.16] | paired_t | 0.0414 | 0.0828 | 0.0414 | 0.0645 | 2/10 | 7/10 |

### k4-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k4 | 10 | 58.73 ± 19.75 | 61.99 ± 14.83 |
| ours_top20_first_degree_main_k4 | 10 | 29.88 ± 23.82 | 27.32 ± 18.98 |
| original_first_degree_main_k4 | 10 | 27.49 ± 21.45 | 24.71 ± 14.48 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k4 vs original_first_degree_main_k4 | +2.39 | [-9.17, +13.95] | paired_t | 0.6509 | 0.6509 | 0.6509 | 0.7422 | 5/10 | 4/10 |
| ours_top20_first_degree_main_k4 vs text_only_k4 | -28.85 | [-47.51, -10.18] | paired_t | 0.0068 | 0.0135 | 0.0068 | 0.0098 | 1/10 | 9/10 |

### k8-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k8 | 10 | 59.14 ± 20.36 | 63.65 ± 11.60 |
| original_first_degree_main_k8 | 10 | 42.77 ± 22.81 | 43.36 ± 19.04 |
| ours_top20_first_degree_main_k8 | 10 | 40.29 ± 25.55 | 41.09 ± 20.87 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k8 vs original_first_degree_main_k8 | -2.48 | [-10.18, +5.22] | paired_t | 0.4846 | 0.4846 | 0.4846 | 0.6250 | 5/10 | 6/10 |
| ours_top20_first_degree_main_k8 vs text_only_k8 | -18.85 | [-37.12, -0.58] | paired_t | 0.0444 | 0.0889 | 0.0444 | 0.0371 | 1/10 | 10/10 |

### k16-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k16 | 10 | 58.52 ± 19.21 | 62.86 ± 9.59 |
| original_first_degree_main_k16 | 10 | 48.94 ± 24.22 | 51.24 ± 20.24 |
| ours_top20_first_degree_main_k16 | 10 | 42.56 ± 23.76 | 43.36 ± 20.18 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k16 vs original_first_degree_main_k16 | -6.39 | [-15.86, +3.09] | paired_t | 0.1615 | 0.1615 | 0.1615 | 0.0742 | 2/10 | 5/10 |
| ours_top20_first_degree_main_k16 vs text_only_k16 | -15.97 | [-33.47, +1.54] | paired_t | 0.0692 | 0.1383 | 0.0692 | 0.0840 | 2/10 | 10/10 |

### k100-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k100 | 10 | 69.01 ± 2.12 | 69.14 ± 1.60 |
| ours_top20_first_degree_main_k100 | 10 | 68.75 ± 2.44 | 68.94 ± 1.84 |
| text_only_k100 | 10 | 68.60 ± 0.86 | 68.65 ± 0.60 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k100 vs original_first_degree_main_k100 | -0.26 | [-0.84, +0.33] | paired_t | 0.3473 | 0.6946 | 0.3473 | 0.4922 | 5/10 | 6/10 |
| ours_top20_first_degree_main_k100 vs text_only_k100 | +0.15 | [-1.49, +1.79] | paired_t | 0.8409 | 0.8409 | 0.8409 | 0.6953 | 6/10 | 6/10 |

