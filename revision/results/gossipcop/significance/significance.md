## F1 (fake)

### Full-scale

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main | 10 | 62.98 ± 1.64 | 62.78 ± 1.26 |
| ours_top20_legacy_main | 3 | 62.63 ± 2.74 | 61.71 ± 0.00 |
| ours_top20_first_degree_main | 10 | 61.83 ± 1.44 | 61.70 ± 0.86 |
| ours_top20_first_degree_main_wo_gp | 3 | 61.72 ± 3.49 | 61.07 ± 0.00 |
| text_only | 10 | 61.53 ± 1.54 | 61.38 ± 1.13 |
| ours_top20_first_degree_main_wo_in | 3 | 60.53 ± 0.62 | 60.17 ± 0.00 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main vs original_first_degree_main | -1.16 | [-2.78, +0.31] | hierarchical_bootstrap | 0.1278 | 0.6390 | 0.0825 | 0.0840 | 3/10 | 2/10 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_gp | -0.23 | [-3.92, +2.70] | hierarchical_bootstrap | 0.9148 | 1.0000 | 0.9093 | 1.0000 | 2/3 | 1/3 |
| ours_top20_first_degree_main vs ours_top20_first_degree_main_wo_in | +0.96 | [-1.06, +3.04] | hierarchical_bootstrap | 0.3608 | 1.0000 | 0.2215 | 0.2500 | 3/3 | 1/3 |
| ours_top20_first_degree_main vs ours_top20_legacy_main | -1.14 | [-4.34, +1.46] | hierarchical_bootstrap | 0.4466 | 1.0000 | 0.5162 | 1.0000 | 2/3 | 1/3 |
| ours_top20_first_degree_main vs text_only | +0.30 | [-1.50, +1.96] | hierarchical_bootstrap | 0.7028 | 1.0000 | 0.6797 | 0.4316 | 8/10 | 2/10 |

### k2-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k2 | 10 | 33.02 ± 9.48 | 35.72 ± 2.32 |
| ours_top20_first_degree_main_k2 | 10 | 31.09 ± 6.17 | 31.65 ± 4.69 |
| original_first_degree_main_k2 | 10 | 30.92 ± 4.74 | 30.84 ± 3.86 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k2 vs original_first_degree_main_k2 | +0.17 | [-3.42, +3.77] | paired_t | 0.9153 | 1.0000 | 0.9153 | 1.0000 | 5/10 | 8/10 |
| ours_top20_first_degree_main_k2 vs text_only_k2 | -1.93 | [-8.30, +4.44] | paired_t | 0.5102 | 1.0000 | 0.5102 | 0.4922 | 5/10 | 9/10 |

### k4-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k4 | 10 | 35.64 ± 2.41 | 36.20 ± 0.83 |
| ours_top20_first_degree_main_k4 | 10 | 31.79 ± 4.67 | 32.09 ± 3.42 |
| original_first_degree_main_k4 | 10 | 31.76 ± 5.32 | 32.20 ± 3.80 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k4 vs original_first_degree_main_k4 | +0.03 | [-2.27, +2.33] | paired_t | 0.9772 | 0.9772 | 0.9772 | 0.3750 | 4/10 | 8/10 |
| ours_top20_first_degree_main_k4 vs text_only_k4 | -3.85 | [-8.04, +0.33] | paired_t | 0.0669 | 0.1338 | 0.0669 | 0.0488 | 2/10 | 9/10 |

### k8-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| text_only_k8 | 10 | 35.07 ± 4.39 | 36.28 ± 0.98 |
| ours_top20_first_degree_main_k8 | 10 | 34.96 ± 4.47 | 35.99 ± 1.69 |
| original_first_degree_main_k8 | 10 | 34.57 ± 3.92 | 35.09 ± 2.94 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k8 vs original_first_degree_main_k8 | +0.39 | [-2.27, +3.04] | paired_t | 0.7491 | 1.0000 | 0.7491 | 0.7695 | 6/10 | 9/10 |
| ours_top20_first_degree_main_k8 vs text_only_k8 | -0.10 | [-4.98, +4.77] | paired_t | 0.9622 | 1.0000 | 0.9622 | 0.7695 | 7/10 | 9/10 |

### k16-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| ours_top20_first_degree_main_k16 | 10 | 34.35 ± 4.18 | 35.24 ± 2.10 |
| original_first_degree_main_k16 | 10 | 33.89 ± 4.37 | 34.74 ± 1.96 |
| text_only_k16 | 10 | 33.45 ± 7.79 | 35.49 ± 3.20 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k16 vs original_first_degree_main_k16 | +0.46 | [-0.53, +1.45] | paired_t | 0.3176 | 0.6353 | 0.3176 | 0.8457 | 5/10 | 9/10 |
| ours_top20_first_degree_main_k16 vs text_only_k16 | +0.90 | [-4.13, +5.92] | paired_t | 0.6954 | 0.6954 | 0.6954 | 0.6953 | 5/10 | 10/10 |

### k100-shot

| System | Seeds | F1 (fake) mean ± std | F1 (fake) trimmed mean ± std |
|---|---|---|---|
| original_first_degree_main_k100 | 10 | 43.63 ± 3.79 | 43.87 ± 3.01 |
| text_only_k100 | 10 | 43.16 ± 4.03 | 43.33 ± 3.13 |
| ours_top20_first_degree_main_k100 | 10 | 43.14 ± 3.98 | 43.23 ± 3.31 |

| Comparison | ΔF1 (fake) (pts) | 95% CI | Primary test | p | p (Holm) | p paired t | p Wilcoxon | seeds A>B | McNemar p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ours_top20_first_degree_main_k100 vs original_first_degree_main_k100 | -0.49 | [-1.14, +0.16] | paired_t | 0.1200 | 0.2400 | 0.1200 | 0.0840 | 3/10 | 9/10 |
| ours_top20_first_degree_main_k100 vs text_only_k100 | -0.02 | [-3.55, +3.52] | paired_t | 0.9925 | 0.9925 | 0.9925 | 1.0000 | 6/10 | 9/10 |

