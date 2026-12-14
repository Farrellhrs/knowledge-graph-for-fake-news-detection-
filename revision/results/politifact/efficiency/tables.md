| System | Seeds | s / epoch | Training h | Peak memory GB | Trainable params (M) | Coarse nodes (mean / p95) | Fine nodes (mean) |
|---|---|---|---|---|---|---|---|
| original_first_degree_main | 10 | 34 | 0.9 | 1.22 | 8.76 | 395.9 / 821 | 40.2 |
| ours_top20_first_degree_filtered | 3 | 14 | 0.4 | 0.39 | 8.76 | 20.0 / 20 | 2.6 |
| ours_top20_first_degree_main | 10 | 13 | 0.4 | 0.40 | 8.76 | 20.0 / 20 | 2.5 |
| ours_top20_first_degree_main_wo_gp | 3 | 12 | 0.3 | 0.39 | 8.76 | 20.0 / 20 | 2.5 |
| ours_top20_first_degree_main_wo_in | 3 | 13 | 0.4 | 0.40 | 8.76 | 20.0 / 20 | 2.5 |
| ours_top20_first_degree_noise_p100 | 3 | 14 | 0.4 | 0.40 | 8.76 | 19.9 / 20 | 2.9 |
| ours_top20_first_degree_noise_p50 | 3 | 14 | 0.4 | 0.40 | 8.76 | 20.0 / 20 | 2.8 |
| ours_top20_legacy_main | 3 | 14 | 0.4 | 0.40 | 8.76 | 20.0 / 20 | 20.0 |
| text_only | 10 | 9 | 0.3 | 0.38 | 7.68 | - / - | - |

Ours vs original KAPALM: 3.09x less peak memory, 60.6% less training time, 19.8x smaller coarse graphs.
