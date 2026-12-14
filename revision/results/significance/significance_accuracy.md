## Accuracy

### Full-scale

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| text_only | 10 | 93.41 ± 0.21 | 93.42 ± 0.12 |
| original_first_degree_main | 10 | 93.28 ± 0.14 | 93.29 ± 0.07 |
| ours_top20_first_degree_main | 10 | 93.26 ± 0.22 | 93.25 ± 0.18 |
| ours_top20_legacy_main | 3 | 93.25 ± 0.06 | 93.23 ± 0.00 |
| ours_top20_first_degree_main_wo_in | 3 | 93.16 ± 0.07 | 93.18 ± 0.00 |
| ours_top20_first_degree_main_wo_gp | 3 | 93.15 ± 0.35 | 93.14 ± 0.00 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main vs original_first_degree_main | -0.02 | [-0.21, +0.16] | hierarchical_bootstrap | 0.7814 | 1.0000 | 0.6290 | 0.6758 | 4/10 | 0/10 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_gp | -0.02 | [-0.41, +0.37] | hierarchical_bootstrap | 0.9232 | 1.0000 | 0.9261 | 0.7500 | 1/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_in | -0.04 | [-0.41, +0.34] | hierarchical_bootstrap | 0.8520 | 1.0000 | 0.2254 | 0.5000 | 0/3 | 0/3 |
| ours_top20_first_degree_main vs ours_top20_legacy_main | -0.12 | [-0.39, +0.15] | hierarchical_bootstrap | 0.3812 | 1.0000 | 0.0025 | 0.2500 | 0/3 | 0/3 |
| ours_top20_first_degree_main vs text_only | -0.15 | [-0.42, +0.11] | hierarchical_bootstrap | 0.2398 | 1.0000 | 0.0755 | 0.0586 | 3/10 | 1/10 |

### k2-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k2 | 10 | 60.02 ± 6.85 | 60.77 ± 5.36 |
| original_first_degree_main_k2 | 10 | 59.46 ± 9.28 | 61.32 ± 5.38 |
| text_only_k2 | 10 | 46.79 ± 11.07 | 46.00 ± 9.01 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k2 vs original_first_degree_main_k2 | +0.55 | [-1.87, +2.97] | paired_t | 0.6171 | 0.6171 | 0.6171 | 0.3223 | 3/10 | 8/10 |
| ours_top20_first_degree_main_k2 vs text_only_k2 | +13.23 | [+4.86, +21.60] | paired_t | 0.0060 | 0.0120 | 0.0060 | 0.0137 | 8/10 | 10/10 |

### k4-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k4 | 10 | 60.03 ± 7.64 | 61.32 ± 4.95 |
| original_first_degree_main_k4 | 10 | 59.02 ± 10.36 | 60.74 ± 7.38 |
| text_only_k4 | 10 | 48.59 ± 10.69 | 48.44 ± 8.95 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k4 vs original_first_degree_main_k4 | +1.02 | [-1.70, +3.74] | paired_t | 0.4197 | 0.4197 | 0.4197 | 0.3750 | 7/10 | 7/10 |
| ours_top20_first_degree_main_k4 vs text_only_k4 | +11.44 | [+3.29, +19.59] | paired_t | 0.0113 | 0.0226 | 0.0113 | 0.0273 | 8/10 | 10/10 |

### k8-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k8 | 10 | 60.03 ± 9.35 | 61.84 ± 5.06 |
| ours_top20_first_degree_main_k8 | 10 | 60.01 ± 8.71 | 61.48 ± 5.42 |
| text_only_k8 | 10 | 47.00 ± 10.24 | 46.30 ± 7.94 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k8 vs original_first_degree_main_k8 | -0.02 | [-0.83, +0.79] | paired_t | 0.9568 | 0.9568 | 0.9568 | 0.2754 | 3/10 | 8/10 |
| ours_top20_first_degree_main_k8 vs text_only_k8 | +13.01 | [+4.02, +22.00] | paired_t | 0.0096 | 0.0192 | 0.0096 | 0.0273 | 9/10 | 10/10 |

### k16-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k16 | 10 | 59.54 ± 6.15 | 59.80 ± 4.38 |
| original_first_degree_main_k16 | 10 | 59.15 ± 6.68 | 59.61 ± 5.15 |
| text_only_k16 | 10 | 47.37 ± 10.54 | 46.70 ± 8.68 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k16 vs original_first_degree_main_k16 | +0.39 | [-0.62, +1.40] | paired_t | 0.4069 | 0.4069 | 0.4069 | 0.4922 | 6/10 | 8/10 |
| ours_top20_first_degree_main_k16 vs text_only_k16 | +12.18 | [+4.12, +20.23] | paired_t | 0.0076 | 0.0153 | 0.0076 | 0.0137 | 9/10 | 10/10 |

### k100-shot

| System | Seeds | Accuracy mean ± std | Accuracy trimmed mean ± std |
|---|---|---|---|
| text_only_k100 | 10 | 69.58 ± 3.11 | 69.78 ± 2.36 |
| ours_top20_first_degree_main_k100 | 10 | 69.36 ± 3.71 | 69.72 ± 2.99 |
| original_first_degree_main_k100 | 10 | 68.93 ± 3.29 | 69.10 ± 2.41 |

| Comparison | ΔAccuracy (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k100 vs original_first_degree_main_k100 | +0.43 | [-0.37, +1.23] | paired_t | 0.2571 | 0.5143 | 0.2571 | 0.2754 | 6/10 | 9/10 |
| ours_top20_first_degree_main_k100 vs text_only_k100 | -0.23 | [-1.01, +0.56] | paired_t | 0.5331 | 0.5331 | 0.5331 | 0.4922 | 4/10 | 9/10 |

