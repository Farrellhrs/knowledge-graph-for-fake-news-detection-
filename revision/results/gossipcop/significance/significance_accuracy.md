## Accuracy

### Full-scale

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| ours_top20_legacy_main | 3 | 83.59 ± 1.10 | 83.27 ± 0.00 |
| original_first_degree_main | 10 | 83.48 ± 0.97 | 83.45 ± 0.75 |
| ours_top20_first_degree_main_wo_gp | 3 | 83.41 ± 1.38 | 83.37 ± 0.00 |
| text_only | 10 | 83.10 ± 0.73 | 83.01 ± 0.54 |
| ours_top20_first_degree_main | 10 | 83.01 ± 0.66 | 82.98 ± 0.42 |
| ours_top20_first_degree_main_wo_in | 3 | 82.27 ± 0.57 | 82.15 ± 0.00 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main vs original_first_degree_main | -0.47 | [-1.14, +0.16] | hierarchical_bootstrap | 0.1466 | 0.7330 | 0.0857 | 0.1367 | 2/10 | 2/10 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_gp | -0.42 | [-2.20, +0.97] | hierarchical_bootstrap | 0.6388 | 1.0000 | 0.6863 | 1.0000 | 2/3 | 1/3 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_in | +0.73 | [-0.48, +2.02] | hierarchical_bootstrap | 0.2530 | 1.0000 | 0.3329 | 0.5000 | 2/3 | 1/3 |
| ours_top20_first_degree_main vs ours_top20_legacy_main | -0.60 | [-2.23, +0.70] | hierarchical_bootstrap | 0.4556 | 1.0000 | 0.5292 | 1.0000 | 2/3 | 1/3 |
| ours_top20_first_degree_main vs text_only | -0.09 | [-0.96, +0.71] | hierarchical_bootstrap | 0.8522 | 1.0000 | 0.7960 | 0.8633 | 6/10 | 2/10 |

### k2-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k2 | 10 | 49.94 ± 16.10 | 50.91 ± 12.62 |
| ours_top20_first_degree_main_k2 | 10 | 48.86 ± 17.14 | 49.39 ± 13.92 |
| text_only_k2 | 10 | 35.70 ± 15.59 | 32.45 ± 7.55 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k2 vs original_first_degree_main_k2 | -1.08 | [-8.19, +6.03] | paired_t | 0.7397 | 0.7397 | 0.7397 | 0.9219 | 6/10 | 8/10 |
| ours_top20_first_degree_main_k2 vs text_only_k2 | +13.16 | [-2.41, +28.73] | paired_t | 0.0883 | 0.1765 | 0.0883 | 0.1934 | 6/10 | 9/10 |

### k4-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k4 | 10 | 51.06 ± 11.63 | 52.98 ± 5.86 |
| original_first_degree_main_k4 | 10 | 49.45 ± 12.47 | 50.84 ± 7.78 |
| text_only_k4 | 10 | 33.04 ± 9.59 | 31.46 ± 5.04 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k4 vs original_first_degree_main_k4 | +1.61 | [-2.37, +5.60] | paired_t | 0.3837 | 0.3837 | 0.3837 | 0.0840 | 9/10 | 8/10 |
| ours_top20_first_degree_main_k4 vs text_only_k4 | +18.03 | [+6.93, +29.12] | paired_t | 0.0051 | 0.0102 | 0.0051 | 0.0137 | 8/10 | 9/10 |

### k8-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k8 | 10 | 42.84 ± 12.71 | 42.84 ± 9.69 |
| ours_top20_first_degree_main_k8 | 10 | 41.57 ± 13.92 | 40.79 ± 10.42 |
| text_only_k8 | 10 | 33.27 ± 11.64 | 30.87 ± 5.16 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k8 vs original_first_degree_main_k8 | -1.27 | [-9.22, +6.68] | paired_t | 0.7262 | 0.7262 | 0.7262 | 0.9219 | 5/10 | 9/10 |
| ours_top20_first_degree_main_k8 vs text_only_k8 | +8.30 | [-4.43, +21.04] | paired_t | 0.1742 | 0.3483 | 0.1742 | 0.2754 | 6/10 | 9/10 |

### k16-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k16 | 10 | 45.50 ± 15.42 | 46.07 ± 12.94 |
| ours_top20_first_degree_main_k16 | 10 | 44.51 ± 14.42 | 45.12 ± 12.04 |
| text_only_k16 | 10 | 35.30 ± 15.55 | 32.19 ± 8.48 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k16 vs original_first_degree_main_k16 | -0.99 | [-5.71, +3.73] | paired_t | 0.6467 | 0.6467 | 0.6467 | 0.6953 | 5/10 | 9/10 |
| ours_top20_first_degree_main_k16 vs text_only_k16 | +9.21 | [-3.72, +22.15] | paired_t | 0.1417 | 0.2834 | 0.1417 | 0.1934 | 7/10 | 10/10 |

### k100-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k100 | 10 | 55.38 ± 14.11 | 56.73 ± 11.13 |
| ours_top20_first_degree_main_k100 | 10 | 54.58 ± 14.16 | 55.55 ± 12.06 |
| text_only_k100 | 10 | 53.82 ± 17.38 | 55.87 ± 13.79 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k100 vs original_first_degree_main_k100 | -0.79 | [-2.81, +1.23] | paired_t | 0.3981 | 0.7961 | 0.3981 | 0.6953 | 3/10 | 9/10 |
| ours_top20_first_degree_main_k100 vs text_only_k100 | +0.77 | [-12.67, +14.21] | paired_t | 0.9001 | 0.9001 | 0.9001 | 1.0000 | 5/10 | 9/10 |

