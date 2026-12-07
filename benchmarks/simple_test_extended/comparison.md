# Сравнительная таблица: Simple Test Extended (25 задач)

| Модель / Версия | Итого | 1_arithmetic | 2_algebra | 3_word_gsm | 4_comb_nt | 5_amc_logic | Время |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **phase2_best_step108** | 10/25 (40.0%) | 2/5 | 3/5 | 4/5 | 1/5 | 0/5 | 48.8s |
| **phase2_drill100** | 5/25 (20.0%) | 0/5 | 3/5 | 2/5 | 0/5 | 0/5 | 27.8s |
| **phase2_drill100 [BOS0]** | 9/25 (36.0%) | 1/5 | 3/5 | 4/5 | 1/5 | 0/5 | 19.1s |
| **phase2_drill100 [NoBOS0]** | 12/25 (48.0%) | 3/5 | 3/5 | 4/5 | 1/5 | 1/5 | 24.9s |
| **phase2_mix_step2092** | 11/25 (44.0%) | 1/5 | 3/5 | 4/5 | 3/5 | 0/5 | 48.0s |
| **phase3_mb1100** | 14/25 (56.0%) | 4/5 | 3/5 | 4/5 | 3/5 | 0/5 | 33.0s |
| **phase3_mb1100 [Persist]** | 13/25 (52.0%) | 4/5 | 3/5 | 3/5 | 3/5 | 0/5 | 68.3s |
| **phase3_mb1100 [Reset]** | 14/25 (56.0%) | 4/5 | 3/5 | 4/5 | 3/5 | 0/5 | 34.3s |
| **phase3_mb1100_kit1 [Persist]** | 15/25 (60.0%) | 4/5 | 5/5 | 3/5 | 3/5 | 0/5 | 53.9s |
| **phase3_mb1100_kit1 [Reset]** | 14/25 (56.0%) | 4/5 | 3/5 | 4/5 | 3/5 | 0/5 | 32.3s |
| **phase3_mb1100_kit2 [Persist]** | 14/25 (56.0%) | 5/5 | 2/5 | 4/5 | 3/5 | 0/5 | 58.4s |
| **phase3_mb1100_kit2 [Reset]** | 15/25 (60.0%) | 5/5 | 3/5 | 4/5 | 3/5 | 0/5 | 55.1s |
| **phase3_mb2050_kit [Persist]** | 13/25 (52.0%) | 4/5 | 4/5 | 2/5 | 2/5 | 1/5 | 57.5s |
| **phase3_mb2050_kit [Reset]** | 14/25 (56.0%) | 3/5 | 3/5 | 5/5 | 3/5 | 0/5 | 44.9s |

## Детализация по задачам

| # | Категория | Задача | Эталон | phase2_best_step108 | phase2_drill100 | phase2_drill100 [BOS0] | phase2_drill100 [NoBOS0] | phase2_mix_step2092 | phase3_mb1100 | phase3_mb1100 [Persist] | phase3_mb1100 [Reset] | phase3_mb1100_kit1 [Persist] | phase3_mb1100_kit1 [Reset] | phase3_mb1100_kit2 [Persist] | phase3_mb1100_kit2 [Reset] | phase3_mb2050_kit [Persist] | phase3_mb2050_kit [Reset] |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `1_arithmetic` | Степени и умножение | `140` | 140 (OK) | 4 (MISS) | - (MISS) | 140 (OK) | 4 (MISS) | 140 (OK) | 140 (OK) | 140 (OK) | 140 (OK) | 140 (OK) | 140 (OK) | 140 (OK) | 140 (OK) | 140 (OK) |
| 2 | `1_arithmetic` | Логарифмы со скобками | `8` | 8 (OK) | 7 (MISS) | 8 (OK) | 8 (OK) | 7 (MISS) | 8 (OK) | 8 (OK) | 8 (OK) | 8 (OK) | 8 (OK) | 8 (OK) | 8 (OK) | 8 (OK) | 8 (OK) |
| 3 | `1_arithmetic` | Дроби и общий знаменатель | `27` | 0 (MISS) | 55 (MISS) | 55 (MISS) | 55 (MISS) | 11 (MISS) | 27 (OK) | 27 (OK) | 27 (OK) | 27 (OK) | 27 (OK) | 27 (OK) | 27 (OK) | 27 (OK) | 27 (OK) |
| 4 | `1_arithmetic` | Остаток степени | `7` | 9 (MISS) | 1 (MISS) | 1 (MISS) | 7 (OK) | 9 (MISS) | 7 (OK) | 7 (OK) | 7 (OK) | 7 (OK) | 7 (OK) | 7 (OK) | 7 (OK) | 1 (MISS) | 1 (MISS) |
| 5 | `1_arithmetic` | Корни и порядок действий | `24` | 4 (MISS) | 14 (MISS) | 1 (MISS) | 12 (MISS) | 24 (OK) | 64 (MISS) | 232 (MISS) | 64 (MISS) | 232 (MISS) | 64 (MISS) | 24 (OK) | 24 (OK) | 24 (OK) | 72 (MISS) |
| 6 | `2_algebra` | Линейное уравнение со скобками | `10` | 10 (OK) | 10 (OK) | 10 (OK) | 10 (OK) | 10 (OK) | 10 (OK) | 10 (OK) | 10 (OK) | 10 (OK) | 10 (OK) | 10 (OK) | 10 (OK) | 10 (OK) | 10 (OK) |
| 7 | `2_algebra` | Система двух уравнений | `9` | 19 (MISS) | 1637 (MISS) | 8 (MISS) | -34 (MISS) | 438 (MISS) | 158 (MISS) | - (MISS) | 158 (MISS) | 9 (OK) | 158 (MISS) | - (MISS) | - (MISS) | 6 (MISS) | 7 (MISS) |
| 8 | `2_algebra` | Сумма квадратов корней | `65` | 65 (OK) | 65 (OK) | 65 (OK) | 65 (OK) | 65 (OK) | 65 (OK) | 76 (MISS) | 65 (OK) | 65 (OK) | 65 (OK) | 9 (MISS) | 65 (OK) | 65 (OK) | 65 (OK) |
| 9 | `2_algebra` | Сумма арифметической прогрессии | `348` | 1 (MISS) | 1 (MISS) | 1 (MISS) | 12 (MISS) | 1 (MISS) | 348 (OK) | 348 (OK) | 348 (OK) | 348 (OK) | 348 (OK) | 360 (MISS) | 348 (OK) | 348 (OK) | 348 (OK) |
| 10 | `2_algebra` | Член геометрической прогрессии | `96` | 96 (OK) | 96 (OK) | 96 (OK) | 96 (OK) | 96 (OK) | 384 (MISS) | 96 (OK) | 384 (MISS) | 96 (OK) | 384 (MISS) | 96 (OK) | 48 (MISS) | 96 (OK) | 48 (MISS) |
| 11 | `3_word_gsm` | Средняя скорость на двух участках | `66` | 66 (OK) | 66 (OK) | 66 (OK) | 66 (OK) | 66 (OK) | 66 (OK) | 1 (MISS) | 66 (OK) | 154 (MISS) | 66 (OK) | 4410 (MISS) | 2286 (MISS) | 4410 (MISS) | 66 (OK) |
| 12 | `3_word_gsm` | Последовательные проценты | `99` | 99 (OK) | 36 (MISS) | 99 (OK) | 99 (OK) | 99 (OK) | 99 (OK) | 99 (OK) | 99 (OK) | 99 (OK) | 99 (OK) | 99 (OK) | 99 (OK) | 99 (OK) | 99 (OK) |
| 13 | `3_word_gsm` | Совместная работа труб | `4` | 1 (MISS) | 1 (MISS) | 1 (MISS) | 1 (MISS) | 12 (MISS) | 12 (MISS) | 4 (OK) | 12 (MISS) | 4 (OK) | 12 (MISS) | 4 (OK) | 4 (OK) | 12 (MISS) | 4 (OK) |
| 14 | `3_word_gsm` | Покупка со скидкой | `50` | 50 (OK) | 50 (OK) | 50 (OK) | 50 (OK) | 50 (OK) | 50 (OK) | 74 (MISS) | 50 (OK) | 50 (OK) | 50 (OK) | 50 (OK) | 50 (OK) | 58 (MISS) | 50 (OK) |
| 15 | `3_word_gsm` | Пропорция в классе | `16` | 16 (OK) | 24 (MISS) | 16 (OK) | 16 (OK) | 16 (OK) | 16 (OK) | 16 (OK) | 16 (OK) | 2 (MISS) | 16 (OK) | 16 (OK) | 16 (OK) | 16 (OK) | 16 (OK) |
| 16 | `4_comb_nt` | Количество делителей | `12` | 12 (OK) | 16 (MISS) | 12 (OK) | 12 (OK) | 12 (OK) | 12 (OK) | 12 (OK) | 12 (OK) | 12 (OK) | 12 (OK) | 24 (MISS) | 12 (OK) | 24 (MISS) | 12 (OK) |
| 17 | `4_comb_nt` | Трёхзначные числа без повторений | `60` | 1 (MISS) | 1 (MISS) | 1 (MISS) | 1 (MISS) | 1 (MISS) | 60 (OK) | 60 (OK) | 60 (OK) | 60 (OK) | 60 (OK) | 60 (OK) | 60 (OK) | 60 (OK) | 60 (OK) |
| 18 | `4_comb_nt` | НОД и НОК | `78` | 60 (MISS) | 42 (MISS) | 1080 (MISS) | 1080 (MISS) | 78 (OK) | 42 (MISS) | 306 (MISS) | 42 (MISS) | 78 (OK) | 42 (MISS) | 35 (MISS) | 120 (MISS) | 120 (MISS) | 42 (MISS) |
| 19 | `4_comb_nt` | Сумма двузначных кратных 11 | `495` | 99 (MISS) | 100 (MISS) | 22 (MISS) | 55 (MISS) | 240 (MISS) | 484 (MISS) | 4950 (MISS) | 484 (MISS) | 275 (MISS) | 484 (MISS) | 495 (OK) | 88 (MISS) | 4779 (MISS) | 121 (MISS) |
| 20 | `4_comb_nt` | Периметр и площадь треугольника | `90` | 75 (MISS) | 75 (MISS) | 75 (MISS) | 75 (MISS) | 90 (OK) | 90 (OK) | 90 (OK) | 90 (OK) | 96 (MISS) | 90 (OK) | 90 (OK) | 90 (OK) | 90 (OK) | 90 (OK) |
| 21 | `5_amc_logic` | Движение со смещением старта | `6` | 1 (MISS) | 1 (MISS) | 1 (MISS) | 1 (MISS) | - (MISS) | 3 (MISS) | 3 (MISS) | 3 (MISS) | 9 (MISS) | 3 (MISS) | - (MISS) | 9 (MISS) | 6 (OK) | 9 (MISS) |
| 22 | `5_amc_logic` | Делители числа со степенью | `16` | 8 (MISS) | 8 (MISS) | 4 (MISS) | 12 (MISS) | 3 (MISS) | 13 (MISS) | 0 (MISS) | 13 (MISS) | 0 (MISS) | 13 (MISS) | 0 (MISS) | 9 (MISS) | 15 (MISS) | 8 (MISS) |
| 23 | `5_amc_logic` | Палиндромы с ограничением | `5` | 32 (MISS) | 9 (MISS) | 40 (MISS) | 5 (OK) | 9 (MISS) | 903 (MISS) | 4 (MISS) | 903 (MISS) | 0 (MISS) | 9 (MISS) | 3 (MISS) | - (MISS) | 0 (MISS) | 12 (MISS) |
| 24 | `5_amc_logic` | Алгебраическое разложение и перебор | `10` | 12 (MISS) | 43 (MISS) | 23 (MISS) | 12 (MISS) | 9 (MISS) | 19 (MISS) | 0 (MISS) | 19 (MISS) | - (MISS) | 19 (MISS) | - (MISS) | - (MISS) | 8 (MISS) | 0 (MISS) |
| 25 | `5_amc_logic` | Арифметические прогрессии | `276` | 2 (MISS) | -66 (MISS) | -48 (MISS) | -66 (MISS) | 355 (MISS) | 26 (MISS) | 1560 (MISS) | 26 (MISS) | 512 (MISS) | - (MISS) | - (MISS) | 448 (MISS) | - (MISS) | - (MISS) |
