# Полное описание архитектуры RWKV-Extended v0.1

> **Версия системы:** `0.1.0`  
> **Базовые модели:** `RWKV7-G1k-1.5B` (рекуррентное ядро, GPU) + `IFM/K2-Horizon-0.9B` (параметрический банк знаний, CPU/GPU)  
> **Обучаемый интерфейс:** 5 адаптеров (~38.74 млн параметров)  
> **Целевое оборудование:** NVIDIA GeForce RTX 3060 (12 ГБ VRAM)

---

## 1. Общая концепция и схема потока данных

**RWKV-Extended** разделяет когнитивную нагрузку между двумя замороженными моделями разных архитектурных классов:
1. **RWKV-7 "Goose/G1k" (1.5B)** — рекуррентная сеть с линейной сложностью внимания $O(T)$ по длине последовательности и постоянным объёмом памяти $O(1)$ во время генерации. Отвечает за удержание локального контекста, синтаксис и пошаговую авторегрессию.
2. **K2-Horizon (0.9B)** — плотный трансформер (28 слоёв), выступающий в роли внешнего банка параметрических знаний. Вызывается **однократно на границе каждого чанка** (раз в 128 токенов) на сжатом непрерывном софт-промпте из 8 латентных токенов, без авторегрессии.

```mermaid
flowchart LR
    subgraph RWKV["RWKV-7 (1.5B, заморожен, GPU)"]
        X["Чанк токенов (C=128)"] --> Blocks["24 блока RWKV7aBlock"]
        Blocks --> S["Матрицы памяти S_l [B, 24, 32, 64, 64]"]
        Blocks --> H["Скрытые состояния h_l [B, 24, 2048]"]
    end

    subgraph Read["Чтение памяти и формирование запроса"]
        S & H --> Probes["1. DynamicMemoryProbes (~1.11M)"]
        Probes -->|"R_l [B, 24, 8, 2048]"| QProj["2. FactorizedQueryProjection (~25.20M)"]
        Probes -->|"R_l [B, 24, 8, 2048]"| Perc["3. PerceiverSoftPromptAggregator (~9.55M)"]
    end

    subgraph Bank["Банк знаний (CPU / GPU)"]
        Perc -->|"E^(c) [B, 8, 1536]"| K2["K2-Horizon (0.9B, заморожен, слои 9,14,20,27)"]
        K2 -->|"O_bank [B, 32, 1536]"| Cross["4. KnowledgeBankCrossAttention (~2.62M)"]
        QProj -->|"Q [B, 24, 512]"| Cross
    end

    subgraph Write["Реинжекция в состояние RWKV-7"]
        Cross -->|"Z [B, 24, 512]"| Reinj["5. LowRankStateReinjection (r=4, ~0.58M)"]
        Reinj -->|"S_l + tanh(alpha_l) * Delta S_l"| S_next["Обновлённые матрицы S_l^(c+1)"]
    end
```

---

## 2. Базовые замороженные модели

### 2.1. RWKV-7 "Goose/G1k" (1.5B)
* **Конфигурация ([model.py](file:///E:/FirstProj/RWKV_Extended/model.py#L1200-L1250)):** `n_layer = 24`, `n_embd = 2048`, `n_head = 32`, `head_size = 64`, `dim_ffn = 8192` (ReLU² MLP), `vocab_size = 65536`.
* **Матрица ассоциативного состояния:** в каждом слое $l \in \{0,\dots,23\}$ поддерживается:
  * `att.shift`: `[B, 1, 2048]` (сдвиг предыдущего токена),
  * `att.att`: `[B, 32, 64, 64]` (матрица WKV-памяти $S_l$),
  * `ffn.shift`: `[B, 1, 2048]`.
* **Токенизация:** нативный RWKV World Trie токенизатор (`tokenization_rwkv7.py`), без добавления BOS `0`.

### 2.2. K2-Horizon (0.9B)
* **Конфигурация ([configuration_k2_horizon.py](file:///E:/FirstProj/RWKV_Extended/configuration_k2_horizon.py), [modeling_k2_horizon.py](file:///E:/FirstProj/RWKV_Extended/modeling_k2_horizon.py)):** 28 слоёв, `d_llm = 1536`, GQA (`32` Q-головы, `8` KV-голов, `head_dim = 64`), `dim_ffn = 5120` (SwiGLU), YaRN RoPE.
* **Извлечение знаний:** подаётся непрерывный софт-промпт $E^{(c)} \in \mathbb{R}^{B \times 8 \times 1536}$ с явными `position_ids = [0..7]`. Извлекаются скрытые состояния слоёв `(9, 14, 20, 27)`, конкатенируемые в $O_{\text{bank}} \in \mathbb{R}^{B \times 32 \times 1536}$.

---

## 3. Архитектура 5 обучаемых адаптеров (~38.74M параметров)

Все адаптеры реализованы в [model.py](file:///E:/FirstProj/RWKV_Extended/model.py#L755-L1190) и векторизованы по 24 слоям через `einsum` с сохранением совместимости весов.

### 3.1. `DynamicMemoryProbes` (~1.11M)
Считывает информацию из матриц памяти $S_l$ без их разрушения:
* Базовые обучаемые ключи $P_{\text{base}} \in \mathbb{R}^{24 \times 8 \times 32 \times 64}$.
* Динамическая поправка от последнего скрытого состояния чанка $h_l^{(c)} \in \mathbb{R}^{B \times 2048}$ через `Linear(2048, 256) -> SiLU -> Linear(256, 512)` с послойным масштабом `layer_scales`.
* Векторизованное считывание `forward_all_layers`:
  $$R_l = \text{einsum}(\text{'blmhd,blhdk->blmhk'}, P_l, S_l) \in \mathbb{R}^{B \times 24 \times 8 \times 2048}$$

### 3.2. `FactorizedQueryProjection` (~25.20M)
Преобразует считанные представления $R_l$ в послойные запросы $Q \in \mathbb{R}^{B \times 24 \times 512}$:
* Общая проекция по 8 зондам каждой головы: `Linear(512, 64)`.
* 24 послойные матрицы `Linear(2048, 512)`, исполняемые одним батчированным `einsum('bld,lod->blo', ...)` без питоновского цикла.

### 3.3. `PerceiverSoftPromptAggregator` (~9.55M)
Сжимает 192 вектора ($24 \text{ слоя} \times 8 \text{ зондов}$) размерности $2048$ в $K=8$ софт-токенов $E^{(c)} \in \mathbb{R}^{B \times 8 \times 1536}$:
* Эмбеддинги слоёв и зондов + проекция `2048 -> 512`.
* 2 блока `Cross-Attention` + `Self-Attention` + SwiGLU/SiLU FFN над 8 обучаемыми латентами.
* Выходная проекция `512 -> 1536`, `RMSNorm` и обучаемый скалярный множитель `scale_factor` (хранится в `float32`, калибруется под норму матрицы эмбеддингов K2-Horizon $\approx 0.0237$).

### 3.4. `KnowledgeBankCrossAttention` (~2.62M)
Связывает запросы $Q \in \mathbb{R}^{B \times 24 \times 512}$ с выходами K2-Horizon $O_{\text{bank}} \in \mathbb{R}^{B \times 32 \times 1536}$:
* Проекция `O_bank`: `1536 -> 512`, `LayerNorm` на Q и KV.
* 8-головый `MultiheadAttention` (`d_attn = 512`) + FFN (`512 -> 1024 -> 512`) $\to Z \in \mathbb{R}^{B \times 24 \times 512}$.

### 3.5. `LowRankStateReinjection` (~0.58M, ранг $r=4$)
Формирует дельту $\Delta S_l$ для обновления ассоциативной памяти $S_l$:
1. **Pre-Norm входа:** `self.in_norm = nn.RMSNorm(576)` на $[z_l + \text{layer\_embed}_l,\ \text{head\_embed}_h]$, выравнивающий масштабы перед MLP.
2. **MLP:** `576 -> 512 (SiLU) -> 512` (разбивается на $u, v \in \mathbb{R}^{B \times 24 \times 32 \times 4 \times 64}$).
3. **L2-нормализация факторов:** $u = \text{normalize}(u)$, $v = \text{normalize}(v)$ по `head_dim=64`. Это гарантирует $\|u_i v_i^\top\|_F = 1$ и ограничивает норму $\Delta S_{l,h}$ сверху рангом $r=4$.
4. **Гейтированное обновление в `float32`:**
   $$\Delta S_l = \sum_{i=1}^4 u_{l,i} v_{l,i}^\top, \quad S_l^{(c+1)} = S_l^{(c)} + \tanh(\alpha_l) \cdot \Delta S_l$$
   Скалярный параметр $\alpha_l$ хранится и обновляется в **`torch.float32`** (защита от квантования `BFloat16 ULP Stall` на `0.1245`), а метод возвращает `gated_delta_s = tanh(alpha_l) * Delta S_l` для корректного регуляризатора `L_norm`.

---

## 4. Критические оптимизации ядра RWKV-7 (v0.1)

1. **Защита от стирания памяти при инференсе (`T % 16 == 0`):**
   * CUDA-ядро `rwkv7_ampere_core.cu` работает только на длинах, кратных `CHUNK_LEN = 16`.
   * Вызов `cuda_op` строго ограничен условием `(T % 16 == 0)`. Для авторегрессии (`T = 1`) и некратных префиксов используется `rwkv7_pytorch_forward`, исключающий нулевой паддинг (который ранее стирал матрицу памяти в $(0.738)^{15} \approx 0.014$ на каждом токене).
2. **Точность `float32` для аккумуляторов состояния при инференсе:**
   * В `rwkv7_pytorch_forward` при отсутствии градиентов (`not r.requires_grad`) матрица `kv_state` накапливается в `torch.float32`, что предотвращает деградацию памяти на длинных цепочках рассуждений (>1000 токенов).
3. **CUDA Graph fast-path для пошаговой генерации (`B=1, T=1`):**
   * В `RWKV7aLM._forward_one_cuda_graph` ([model.py](file:///E:/FirstProj/RWKV_Extended/model.py#L1260-L1370)) при первом шаге генерации выделяются статические GPU-буферы и записывается `torch.cuda.CUDAGraph()`.
   * Все 24 слоя при `T=1` (включая поэлементный сдвиг `last_x - x` без `MIX6_CUDA`) выполняются одним вызовом `graph.replay()`.
   * Результат на RTX 3060: ускорение с `~25 tok/s` до **`77.20 tok/s`** при нулевом расхождении логитов (`max_diff = 0.0`).

---

## 5. Пайплайн обучения (Фаза 2)

Реализован в [train_phase2.py](file:///E:/FirstProj/RWKV_Extended/train_phase2.py), [src/phase2_lightning_module.py](file:///E:/FirstProj/RWKV_Extended/src/phase2_lightning_module.py), [src/phase2_dataset.py](file:///E:/FirstProj/RWKV_Extended/src/phase2_dataset.py) и [src/phase2_callbacks.py](file:///E:/FirstProj/RWKV_Extended/src/phase2_callbacks.py):

* **Данные:** `NuminaMath-CoT` в бинарном `memmap uint16` (окна по 512 токенов). Первый чанк $C_0$ сэмплируется случайно из кратных 16 (`[32, 48, 64, 80, 96, 112, 128]`) для 100% работы CUDA-ядра, остальные 3 чанка по 128 токенов.
* **Функция потерь:**
  $$\mathcal{L} = \mathcal{L}_{\text{CE}}(\text{logits}_t, \text{target}_{t+1}) + \beta \cdot \frac{\|\text{gated\_delta\_s}\|_F^2}{\|S_l\|_F^2 + \varepsilon}$$
  где цели сдвинуты строго на `+1` токен (`ignore_index=-100` на границе окна).
* **Экономия VRAM (< 7.5 ГБ на RTX 3060 12 ГБ):**
  * `precision="bf16-true"` + `Gradient Checkpointing` (`use_reentrant=False`) на `RWKV7aBlock` и `K2HorizonModel`.
  * Прогон нулевого чанка (`c_idx == 0`) под `torch.no_grad()`, т.к. до первой реинжекции обучаемые параметры не участвуют в графе.
* **Оптимизатор и чекпоинты:**
  * Раздельные группы AdamW: матрицы адаптеров (`lr = 1e-4`, `weight_decay = 0.01`) и скалярные вентили `alpha`, `scale_factor` в `fp32` (`lr = 1e-3`, `weight_decay = 0.0`).
  * Лучший чекпоинт `phase2_adapter_best.pt` выбирается по скользящему среднему `AvgLoss(50)` после накопления полного окна из 50 микробатчей.
* **Диагностика в TensorBoard:** группы `01_loss/`, `02_stability/`, `03_hybrid_gates/`, `04_perf/`, а также `diag/hardest_tokens`, `diag/token_loss_heatmap`, `diag/position_loss_profile` и `diag/sniper_prompts`.

---

## 6. Приложение (CLI & Web Studio v0.1)

* **Вычислительный движок ([app/engine/hybrid_engine.py](file:///E:/FirstProj/RWKV_Extended/app/engine/hybrid_engine.py)):**
  * По умолчанию загружает чекпоинт v0.1 ([checkpoints/phase2/phase2_adapter_step_00500.pt](file:///E:/FirstProj/RWKV_Extended/checkpoints/phase2/phase2_adapter_step_00500.pt)), оффлоадит K2-Horizon на CPU (`VRAM ~7.15 GiB`).
  * **Истинные рекуррентные сессии $O(1)$:** состояния `states` кэшируются в RAM и сохраняются на диск в `app_data/states/{session_id}.pt`. При продолжении диалога подаётся только новое сообщение пользователя без перепрогона истории.
* **API и Web Studio ([app/api/server.py](file:///E:/FirstProj/RWKV_Extended/app/api/server.py), [app/web/](file:///E:/FirstProj/RWKV_Extended/app/web/)):**
  * FastAPI + SSE стриминг токенов, OpenAI-совместимый `/v1/chat/completions`, Swagger `/docs`.
  * В веб-интерфейсе: слайдер усиления гейтов ($\Delta S$), переключатель ризонинга (`<think>` vs `<think></think>\n`), подсветка чанков банка знаний (зелёный/красный), рендеринг Markdown + KaTeX формул, кнопка остановки, индикатор фазы (`RWKV-7` / `K2-Horizon`) и маркер завершения ответа.

---

## 7. Сводка бенчмарков версии v0.1

### MathArena/aime_2026 (30 задач)
| Модель / Версия | Точность (Pass@1) | Завершено без обрыва | Обрывы / Циклы | Средняя длина | Время |
|:---|:---:|:---:|:---:|:---:|:---:|
| **RWKV7-G1k-1.5B** | `0/30` (`0.0%`) | `2/30` (`6.7%`) | `28/30` (`93.33%`) | `9106.9 tok` | `3928.3s` |
| **Hybrid v0.1 (`step_00500`)** | `0/30` (`0.0%`) | `12/30` (`40.0%`) | `18/30` (`60.00%`) | `1974.2 tok` | `871.1s` |
| **Hybrid v0.1 (`step_01553`)** | `0/30` (`0.0%`) | `16/30` (`53.3%`) | `14/30` (`46.67%`) | `1763.4 tok` | `821.3s` |
| **Hybrid v0.1 (`step_04303`)** | `0/30` (`0.0%`) | **`17/30` (`56.7%`)** | **`13/30` (`43.33%`)** | **`1221.5 tok`** | **`564.8s`** |

### Simple Test (5 задач AMC 8 / AMC 10)
| Модель / Версия | Точность | #1 (6) | #2 (16) | #3 (5) | #4 (10) | #5 (276) | Время |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **RWKV7-G1k-1.5B** | `1/5` (`20.0%`) | `0` | `10` | **`5`** | `0` | `1009100` | `556.9s` |
| **Hybrid v0.1 (`step_00500`)** | `1/5` (`20.0%`) | `0` | `8` | **`5`** | `1` | `592` | `158.6s` |
| **Hybrid v0.1 (`step_01553`)** | `1/5` (`20.0%`) | `0` | `64` | **`5`** | `1` | `100` | `153.8s` |
| **Hybrid v0.1 (`step_04303`)** | `1/5` (`20.0%`) | `2` | `9` | **`5`** | `2` | `20` | `281.9s` |
