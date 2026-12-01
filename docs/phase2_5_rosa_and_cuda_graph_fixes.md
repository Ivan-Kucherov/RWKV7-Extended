# Отчёт по диагностике и исправлению проблем инференса (split CUDA Graph) и обучения Фазы 2.5

**Дата:** 2026-11-26  
**Оборудование:** NVIDIA GeForce RTX 3060 12 GB (`BF16`, Windows)

---

## 1. Сбой инференса `CUDA error: device-side assert triggered` и порча генерации

### Симптомы
При запуске бенчмарков (`tests/eval_simple_test.py`) с активной шиной памяти `memory_bus` и пошаговым инференсом (`B=1, T=1`):
- После первого вызова `forward_chunk_knowledge` (на `step=127`) или сразу с 1-го токена второй задачи модель начинала генерировать мусор (`OkayWhya✿ eond...`).
- С `CUDA_LAUNCH_BLOCKING=1` падение воспроизводилось как:
  - `Indexing.cu:1587: Assertion srcIndex < srcSelectDimSize failed` в `TokenRosaModule.forward` (`self.rosa_embed(pred_tokens)`);
  - либо `TensorCompare.cu:109: Assertion input[0] != 0 failed` в `torch.multinomial(probs)` из-за `NaN` в логитах.

### Корневые причины (`model.py`)
При активном `symbolic_contour` пошаговый вызов шёл через `_forward_one_cuda_graph_split` (два отдельных CUDA Graph: `g_early` для слоёв `0..2` и `g_deep` для слоёв `3..23`):
1. **Конфликт адресов GPU-памяти (memory aliasing) между графами и аллокатором PyTorch:**
   `g_early` и `g_deep` захватывались на отдельном `torch.cuda.Stream` без общего `graph_pool_handle()`. После аллокаций и освобождений в `forward_chunk_knowledge` адрес нового тензора `idx` (`next_in`) пересекался с внутренним буфером графа — в трассировке `g_early.replay()` перезаписывал `idx` на GPU своими `float32`-значениями (`4273417178340408379` ≈ `0x3B4E...`).
2. **Порча входного состояния при захвате графа:**
   Прогревочный цикл (`for _ in range(3): _run_early(); _run_deep()`) прогонял `cg_idx=0` поверх `cg_states`, уже клонированных из живых состояний после `prefill`.
3. **Передача внешнего `idx` в `symbolic_contour`:**
   Вместо статического буфера `cache['idx']` в `symbolic_contour(...)` передавался внешний тензор `idx`.

### Решение
- В `model.py` (`_forward_one_cuda_graph_split`):
  - Добавлен единый пул памяти `cg_pool = torch.cuda.graph_pool_handle()` для обоих графов (`torch.cuda.graph(g_early, pool=cg_pool)` и `torch.cuda.graph(g_deep, pool=cg_pool)`).
  - Прогрев и захват графов переведены на нулевые буферы (`torch.zeros_like(...)`), а реальные `states` копируются в `cg_states` уже после завершения захвата.
  - В `symbolic_contour(cache['x_mid'], cache['idx'])` передаётся статический `cache['idx']`.
- В `tests/eval_aime_2026.py` (`generate_and_force_answer`): исправлен пропуск `symbolic_contour=sym_hook` в цикле дожима ответа `\boxed{...}`.

---

## 2. Низкая скорость инференса (~25 tok/s) и оптимизации

### Причины
1. Работа без CUDA Graph (`_forward_eager`) давала ~300+ отдельных запусков ядер на каждый токен (Python-оверхед ~15–20 мс/токен).
2. В `tests/eval_simple_test.py` и `tests/eval_aime_2026.py` модель `K2-Horizon (0.9B)` принудительно оффлоадилась на CPU, что вызывало секундные задержки каждые 128 токенов.
3. В `DynamicSessionEngram` (`src/memory/symbolic_contour.py`) буфер `hash_salts` находился на GPU и копировался на CPU на каждом токене, а также в режиме инференса выполнялся лишний расчёт `unique().tolist()`.

### Решение
- Возвращён исправленный `_forward_one_cuda_graph_split` в `RWKV7aLM.forward()`.
- В `tests/eval_simple_test.py` и `tests/eval_aime_2026.py` загрузка `K2-Horizon (0.9B)` перенесена на GPU (`~5.2 GB` суммарной VRAM на инференсе из `12 GB`).
- В `DynamicSessionEngram` (`src/memory/symbolic_contour.py`) массив солей хранится строго на CPU (`self._hash_salts_cpu`), а отслеживание истории слотов (`unique().tolist()`) выполняется только при `self.training == True`. По CPU-замеру `SymbolicMemoryContour` на `T=1` занимает **`0.73 ms/токен`** (`146.0 ms` на 200 шагов).
- Справочно: для `RWKV-7 1.5B` в `BF16` (~`3 GB` весов) при пропускной способности RTX 3060 (`360 GB/s`) физический предел памяти на `T=1` составляет порядка `60–85 tok/s`.

---

## 3. Связанные исправления обучения Фазы 2.5 (ROSA, данные, чекпоинты)

1. **Поиск по суффиксным ссылкам в `_FallbackSuffixAutomaton.step()` (`src/memory/symbolic_contour.py`):**
   - **Проблема:** проверялся только `cur = self.last`, для которого `self.end_pos[cur] == pos - 1`, поэтому условие `end_pos[cur] + 1 < pos` всегда было `False`, ROSA всегда возвращала `match_len = 0`, не получала градиентов, а `len_gain` застывал на `0.5`.
   - **Решение:** добавлен подъём по цепочке суффиксных ссылок `cur = self.link[cur]` и `Zero-Init` для `out_proj.weight` (без `Zero-Init` включение ROSA на готовом чекпоинте вызывало скачок `loss` до `7.0–8.38` из-за случайного шума `out_proj`).
   - В `train_phase2_5.py` добавлен одноразовый флаг `--reset_rosa_out_proj` для безопасного старта со старых чекпоинтов.

2. **Стабилизация `len_gain` и ускорение обучения `ROSA` (`src/memory/symbolic_contour.py`, `src/phase2_5_memory_module.py`):**
   - **Проблема:** из-за шума одиночных совпадений (`L_match = 1`) и высокого `lr * 5.0` на скалярах `AdamW` линейно снижал `len_gain` (`0.500 -> 0.0175` к шагу 1500), приближая его к отрицательной области.
   - **Решение:** порог срабатывания поднят до `match_lens >= 2.0`; введена гладкая положительная параметризация `eff_gain = 0.05 + 0.25 * F.softplus(self.len_gain)`; в `configure_optimizers` `lr` для `rosa_embed`/`out_proj` повышен до `3 * lr`, а для `rosa.len_gain`/`len_bias` снижен до `0.2 * lr`.

3. **Корректный суммарный счёт шагов и защита потокового датасета (`train_phase2_5.py`, `src/phase2_5_memory_module.py`, `src/phase2_callbacks.py`):**
   - Добавлен `step_offset` (флаг `--step_offset`, по умолчанию `-1` — автоматически считывает `step` из `--resume_ckpt`), чтобы при продолжении обучения чекпоинты, `progress.md` и диагностика не сбрасывали номер шага в `0`.
   - В `train_phase2_5.py` добавлено принудительное ограничение `num_workers <= 1` для `Phase25BatchStreamDataset`, так как при `num_workers > 1` `IterableDataset` без `get_worker_info()` дублирует поток батчей в каждом воркере и перемешивает состояния TBPTT.
