| System | Seeds | s / epoch | Training h | Peak memory GB | Trainable params (M) | Coarse nodes (mean / p95) | Fine nodes (mean) |
|---|---|---|---|---|---|---|---|
| original_first_degree_main | 10 | 22 | 0.6 | 1.12 | 8.76 | 364.3 / 752 | 33.1 |
| ours_top20_first_degree_filtered | 3 | 9 | 0.3 | 0.26 | 8.76 | 20.0 / 20 | 2.9 |
| ours_top20_first_degree_main | 10 | 23 | 0.6 | 0.27 | 8.76 | 20.0 / 20 | 2.8 |
| ours_top20_first_degree_main_wo_gp | 3 | 11 | 0.3 | 0.26 | 8.76 | 20.0 / 20 | 2.8 |
| ours_top20_first_degree_main_wo_in | 3 | 12 | 0.3 | 0.26 | 8.76 | 20.0 / 20 | 2.8 |
| ours_top20_first_degree_noise_p100 | 3 | 10 | 0.3 | 0.26 | 8.76 | 19.9 / 20 | 3.1 |
| ours_top20_first_degree_noise_p50 | 3 | 10 | 0.3 | 0.27 | 8.76 | 20.0 / 20 | 3.0 |
| ours_top20_legacy_main | 3 | 9 | 0.2 | 0.26 | 8.76 | 20.0 / 20 | 20.0 |
| text_only | 10 | 9 | 0.2 | 0.24 | 7.68 | - / - | - |

Ours vs original KAPALM: 4.12x less peak memory, -3.7% less training time, 18.2x smaller coarse graphs.
