# Сравнительная таблица результатов: Simple Test (AMC 8 / AMC 10, 5 задач)

| Модель / Версия | Точность | #1 (6) | #2 (16) | #3 (5) | #4 (10) | #5 (276) | Время |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **RWKV7-G1k-1.5B** | 1/5 (20.0%) | 0 (MISS) | 10 (MISS) | 5 (OK) | 0 (MISS) | 1009100 (MISS) | 556.9s |
| **Hybrid v0.1 (step_01553)** | 1/5 (20.0%) | 0 (MISS) | 64 (MISS) | 5 (OK) | 1 (MISS) | 100 (MISS) | 153.8s |
| **Hybrid v0.1 (step_04303)** | 1/5 (20.0%) | 2 (MISS) | 9 (MISS) | 5 (OK) | 2 (MISS) | 20 (MISS) | 281.9s |
| **Hybrid v0.1 (step_04303)+Memory** | 0/5 (0.0%) | 3 (MISS) | 0 (MISS) | 1 (MISS) | 15 (MISS) | 0 (MISS) | 433.3s |
| **Hybrid v0.1 Phase2.5 (step 750)** | 0/5 (0.0%) | 3 (MISS) | 48 (MISS) | 100 (MISS) | 0 (MISS) | 0 (MISS) | 335.4s |
| **Hybrid v0.1+Memory (step_01000)** | 0/5 (0.0%) | 2 (MISS) | 96 (MISS) | 9 (MISS) | 0 (MISS) | 22071648 (MISS) | 435.5s |
| **Hybrid v0.1: RWKV7 + K2-Horizon (step_00500)** | 1/5 (20.0%) | 0 (MISS) | 8 (MISS) | 5 (OK) | 1 (MISS) | 592 (MISS) | 158.6s |
| **Phase2_5_mem_step300** | 1/5 (20.0%) | 0 (MISS) | 8 (MISS) | 5 (OK) | 20 (MISS) | 320 (MISS) | 53.5s |
| **Phase2_mem_best_step190** | 0/5 (0.0%) | 18 (MISS) | 4 (MISS) | 9 (MISS) | 4 (MISS) | 66 (MISS) | 47.1s |
| **Phase2_mem_step1800** | 2/5 (40.0%) | 6 (OK) | 16 (OK) | 3 (MISS) | - (MISS) | 100 (MISS) | 34.5s |
| **Phase2_mem_step300** | 0/5 (0.0%) | 2 (MISS) | 8 (MISS) | 9 (MISS) | 5 (MISS) | 344 (MISS) | 93.9s |
| **Phase2_mem_step900** | 0/5 (0.0%) | - (MISS) | 32 (MISS) | 8 (MISS) | 20 (MISS) | - (MISS) | 42.1s |
| **Phase3_arith_mb850** | 0/5 (0.0%) | 7 (MISS) | 8 (MISS) | 6 (MISS) | 27 (MISS) | - (MISS) | 57.5s |
| **Phase3_best_mb100** | 0/5 (0.0%) | 0 (MISS) | 64 (MISS) | 17 (MISS) | 1 (MISS) | 55 (MISS) | 58.9s |
| **Phase3_mb1300_Symbolic** | 0/5 (0.0%) | 12 (MISS) | 27 (MISS) | 36 (MISS) | 21 (MISS) | - (MISS) | 27.1s |
| **Phase3_mb150_MemV3 [Persist]** | 0/5 (0.0%) | - (MISS) | 0 (MISS) | 3 (MISS) | 40 (MISS) | 295 (MISS) | 80.5s |
| **Phase3_mb150_MemV3 [Reset]** | 0/5 (0.0%) | 0 (MISS) | 4 (MISS) | 9 (MISS) | 3 (MISS) | 0 (MISS) | 70.8s |
| **Phase3_mb200_default** | 0/5 (0.0%) | 0 (MISS) | 4 (MISS) | 9 (MISS) | 4 (MISS) | -205 (MISS) | 61.2s |
| **Phase3_mb204** | 0/5 (0.0%) | 1 (MISS) | - (MISS) | - (MISS) | 8 (MISS) | 0 (MISS) | 411.4s |
| **RWKV7-G1k-1.5B+Memory** | 0/5 (0.0%) | 9 (MISS) | 28 (MISS) | 27 (MISS) | 2 (MISS) | 274 (MISS) | 469.9s |
| **RWKV7-G1k-1.5B+Memory (step_01000)** | 1/5 (20.0%) | 6 (OK) | 72 (MISS) | 45 (MISS) | 1 (MISS) | 6 (MISS) | 134.1s |
| **RWKV7-MemV46-ep800 [Persist]** | 0/5 (0.0%) | 3 (MISS) | 28 (MISS) | 576 (MISS) | 28 (MISS) | 254 (MISS) | 15.2s |
| **RWKV7-MemV46-ep800 [Reset]** | 0/5 (0.0%) | 0 (MISS) | 3 (MISS) | 16 (MISS) | 16 (MISS) | 13 (MISS) | 19.9s |
| **phase2_best_v46 [BOS0]** | 0/5 (0.0%) | 12 (MISS) | 12 (MISS) | 55 (MISS) | 8 (MISS) | -239 (MISS) | 38.4s |
| **phase2_best_v46 [NoBOS0]** | 0/5 (0.0%) | 12 (MISS) | 8 (MISS) | 90 (MISS) | 8 (MISS) | -66 (MISS) | 44.2s |
