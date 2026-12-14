| System | Seeds | s / epoch | Training h | Peak memory GB | Trainable params (M) | Coarse nodes (mean / p95) | Fine nodes (mean) |
|---|---|---|---|---|---|---|---|
| original_first_degree_main | 10 | 70 | 2.0 | 3.63 | 8.76 | 1028.9 / 2461 | 103.7 |
| ours_top20_first_degree_filtered | 3 | 77 | 2.1 | 0.88 | 8.76 | 19.9 / 20 | 3.1 |
| ours_top20_first_degree_main | 10 | 222 | 6.2 | 9.86 | 8.76 | 20.0 / 20 | 4.4 |
| ours_top20_first_degree_main_wo_gp | 3 | 94 | 2.6 | 0.88 | 8.76 | 20.0 / 20 | 4.4 |
| ours_top20_first_degree_main_wo_in | 3 | 101 | 2.8 | 0.88 | 8.76 | 20.0 / 20 | 4.4 |
| ours_top20_first_degree_noise_p100 | 3 | 80 | 2.2 | 0.90 | 8.76 | 20.0 / 20 | 5.0 |
| ours_top20_first_degree_noise_p50 | 3 | 78 | 2.2 | 0.90 | 8.76 | 20.0 / 20 | 4.7 |
| ours_top20_legacy_main | 3 | 77 | 2.1 | 0.88 | 8.76 | 20.0 / 20 | 20.0 |
| text_only | 10 | 180 | 5.0 | 10.39 | 7.68 | - / - | - |

Ours vs original KAPALM: 0.37x less peak memory, -215.5% less training time, 51.5x smaller coarse graphs.
