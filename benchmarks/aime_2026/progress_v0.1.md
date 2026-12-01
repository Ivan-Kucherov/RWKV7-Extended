# Прогресс бенчмарка MathArena/aime_2026 (v0.1)

| Модель | Задача | Эталон | Предсказание | Статус | Токены | Обрыв | Время | Текущий счёт |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Baseline: RWKV7-G1k-1.5B (Solo) | #1 | 277 | 2 | MISS | 1792 | Да | 33.17s | 0/1 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #2 | 62 | 0 | MISS | 6848 | Да | 98.35s | 0/2 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #3 | 79 | 100 | MISS | 1920 | Да | 28.39s | 0/3 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #4 | 70 | 100 | MISS | 7744 | Да | 111.77s | 0/4 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #5 | 65 | -1 | MISS | 7304 | Нет | 106.06s | 0/5 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #6 | 441 | 1 | MISS | 1808 | Да | 26.46s | 0/6 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #7 | 396 | 720 | MISS | 4864 | Да | 70.64s | 0/7 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #8 | 244 | 1000 | MISS | 6208 | Да | 89.96s | 0/8 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #9 | 29 | 1 | MISS | 960 | Да | 14.9s | 0/9 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #10 | 156 | 15 | MISS | 16384 | Да | 236.5s | 0/10 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #11 | 896 | 4032 | MISS | 6720 | Да | 97.76s | 0/11 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #12 | 161 | 2 | MISS | 16384 | Да | 235.21s | 0/12 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #13 | 39 | 0 | MISS | 10512 | Да | 148.21s | 0/13 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #14 | 681 | 308 | MISS | 16384 | Да | 234.59s | 0/14 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #15 | 83 | 0 | MISS | 4416 | Да | 64.43s | 0/15 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #16 | 178 | 13 | MISS | 15616 | Да | 225.63s | 0/16 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #17 | 243 | 1 | MISS | 3008 | Да | 44.23s | 0/17 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #18 | 503 | 1 | MISS | 16384 | Да | 235.25s | 0/18 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #19 | 279 | 29 | MISS | 16384 | Да | 231.12s | 0/19 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #20 | 190 | 6 | MISS | 16384 | Да | 230.94s | 0/20 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #21 | 50 | 0 | MISS | 7278 | Нет | 102.63s | 0/21 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #22 | 754 | 100 | MISS | 1664 | Да | 24.12s | 0/22 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #23 | 245 | 30 | MISS | 5056 | Да | 71.61s | 0/23 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #24 | 669 | 12345 | MISS | 3296 | Да | 48.74s | 0/24 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #25 | 850 | 200 | MISS | 16384 | Да | 237.59s | 0/25 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #26 | 132 | 7 | MISS | 3968 | Да | 57.95s | 0/26 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #27 | 223 | 10 | MISS | 16384 | Да | 237.42s | 0/27 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #28 | 107 | 4040 | MISS | 8384 | Да | 120.07s | 0/28 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #29 | 157 | 0 | MISS | 16384 | Да | 230.85s | 0/29 |
| Baseline: RWKV7-G1k-1.5B (Solo) | #30 | 393 | 0 | MISS | 16384 | Да | 233.68s | 0/30 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #1 | 277 | 4 | MISS | 2355 | Нет | 34.81s | 0/1 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #2 | 62 | 228 | MISS | 2560 | Да | 37.3s | 0/2 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #3 | 79 | 200 | MISS | 1024 | Да | 15.51s | 0/3 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #4 | 70 | 0 | MISS | 1792 | Да | 26.14s | 0/4 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #5 | 65 | 0 | MISS | 2535 | Нет | 37.23s | 0/5 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #6 | 441 | 22 | MISS | 2412 | Нет | 35.11s | 0/6 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #7 | 396 | 120 | MISS | 1728 | Да | 25.29s | 0/7 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #8 | 244 | 1 | MISS | 2284 | Нет | 33.09s | 0/8 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #9 | 29 | 1 | MISS | 1216 | Да | 18.68s | 0/9 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #10 | 156 | - | MISS | 2432 | Да | 35.72s | 0/10 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #11 | 896 | 1000 | MISS | 1344 | Да | 20.19s | 0/11 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #12 | 161 | 2 | MISS | 1608 | Нет | 24.14s | 0/12 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #13 | 39 | 249 | MISS | 2272 | Да | 33.41s | 0/13 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #14 | 681 | 2308 | MISS | 1819 | Нет | 26.7s | 0/14 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #15 | 83 | 6 | MISS | 3116 | Нет | 45.05s | 0/15 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #16 | 178 | 38423 | MISS | 1147 | Нет | 16.97s | 0/16 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #17 | 243 | 48620 | MISS | 1152 | Да | 17.28s | 0/17 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #18 | 503 | 2 | MISS | 2048 | Да | 30.12s | 0/18 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #19 | 279 | 1098 | MISS | 2472 | Нет | 36.19s | 0/19 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #20 | 190 | 6 | MISS | 1125 | Нет | 16.79s | 0/20 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #21 | 50 | 0 | MISS | 2112 | Да | 30.72s | 0/21 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #22 | 754 | 24728 | MISS | 1368 | Нет | 20.38s | 0/22 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #23 | 245 | - | MISS | 2986 | Нет | 43.27s | 0/23 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #24 | 669 | 10100 | MISS | 1088 | Да | 16.25s | 0/24 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #25 | 850 | 32 | MISS | 3536 | Да | 51.49s | 0/25 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #26 | 132 | 7 | MISS | 992 | Да | 14.85s | 0/26 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #27 | 223 | 10 | MISS | 2048 | Да | 30.16s | 0/27 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #28 | 107 | 2020 | MISS | 4224 | Да | 61.18s | 0/28 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #29 | 157 | 0 | MISS | 1216 | Да | 18.46s | 0/29 |
| Hybrid v0.1: RWKV7 + K2-Horizon (step_00500) | #30 | 393 | 2187 | MISS | 1216 | Да | 18.48s | 0/30 |
