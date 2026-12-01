# Подробная документация: Многоконтурная подсистема памяти (`MultiContourMemoryBus`) и её интеграция в гибрид RWKV-7 + K2-Horizon

## 1. Назначение и влияние на общую архитектуру

В базовой версии гибридной архитектуры (`v0.1`) взаимодействие между рекуррентным ядром **RWKV-7 (1.5B)** и банком знаний **K2-Horizon (0.9B)** строилось исключительно через почанковые матрицы состояний $S_l \in \mathbb{R}^{32 \times 64 \times 64}$ и 32 латентных слота `o_bank` размером $[B, 32, 512]$. Такой контур хорошо переносит общие рассуждения, но имеет три фундаментальных ограничения на длинных математических выводах:
1. **Размытие точных символов и чисел** в сжимающем рекуррентном состоянии $S_l$ (потеря цифр, коэффициентов, скобок и точных идентификаторов).
2. **Ограниченная ёмкость сессионной памяти** на длинных цепочках рассуждений (невозможность точечно обратиться к промежуточному результату, полученному несколько чанков назад, без перезаписи $S_l$).
3. **Накопление ошибок тупиковых веток и паразитных резонансов** в Cross-Attention при многократном обращении к истории рассуждений.

Для решения этих задач поверх существующей шины `Cross-Attention` (`KV_bus`) и ранних слоёв RWKV-7 внедрена трёхконтурная подсистема памяти **`MultiContourMemoryBus`** (суммарно **`12,224,549`** обучаемых параметров).

### Ключевые архитектурные свойства интеграции
- **100% обратная совместимость с `v0.1`**: в `HybridRWKV7KnowledgeBank.__init__` добавлен флаг `enable_memory_bus: bool = False`. При `False` модель не создаёт `self.memory_bus` и полностью воспроизводит граф вычислений и чекпоинты `v0.1`.
- **Изоляция CUDA Graph**: быстрый пошаговый путь `RWKV7aLM._forward_one_cuda_graph` (`B=1, T=1`) активируется только при `symbolic_contour is None`, не ломая существующий режим инференса.
- **Единый Softmax на шине `KV_bus`**: вместо изолированного внимания отдельно к банку и к памяти, `KnowledgeBankCrossAttention` объединяет проекцию K2-Horizon (`32` слота, `source=0`) и сессионную память (`M_sess` слотов, `source=1`) в общую матрицу `kv_bus` с обучаемым `source_type_embed` и единой нормализацией Softmax.

---

## 2. Поток данных и схема взаимодействия

```mermaid
flowchart TD
    Tokens["Токены чанка idx [B, T]"] --> RWKV_Early["RWKV-7 Слои 0..2"]
    RWKV_Early --> Sym["Контур 1: SymbolicMemoryContour (ROSA + DynamicSessionEngram)"]
    Sym -->|"hidden + gate * delta"| RWKV_Deep["RWKV-7 Слои 3..23"]
    RWKV_Deep -->|"layer_hiddens + states"| Probes["DynamicMemoryProbes -> r_all_layers [B, 24, 8, 2048]"]
    Probes --> QProj["FactorizedQueryProjection -> Q [B, 24, 512]"]
    Probes --> Perc["PerceiverSoftPromptAggregator -> E [B, 8, 1536]"]
    Perc --> K2["K2-Horizon (заморожен) -> o_bank [B, 32, 1536]"]

    Probes --> Sem["Контур 2: SemanticMemoryContour (VRAM FIFO 144 КиБ + CPU M+/MemDefrag)"]
    QProj --> Sem
    QProj --> Lar["Барьер 1: LarimarEpisodicMemory + ShadowLedger"]
    Sem --> Lar
    Lar -->|"larimar_slots [B, 4, 512]"| CatSess["Конкатенация сессионных слотов"]
    Sem -->|"sem_slots [1, M_sem, 512]"| CatSess
    CatSess --> Kalma["Барьер 2: GatedKalmaNetOrthogonalizer (Woodbury float32)"]
    Kalma -->|"+ source_type_embed(1)"| KVBus["Единая шина KV_bus [B, 32 + M_sess, 512]"]
    K2 -->|"bank_proj + source_type_embed(0)"| KVBus

    KVBus --> CA["KnowledgeBankCrossAttention + Барьер 3: CoveragePenalty"]
    QProj --> CA
    CA -->|"Z [B, 24, 512]"| Reinj["LowRankStateReinjection -> обновление S_l"]
```

---

## 3. Подробная реализация модулей памяти (`src/memory/`)

### 3.1. Символьный контур (`src/memory/symbolic_contour.py`)
Подключается в `RWKV7aLM._forward_eager` строго после 3-го рекуррентного блока (`i == 2`) при наличии дискретных `token_ids` (`raw_idx`). Отвечает за точное воспроизведение чисел, формул и локальных паттернов токенов.

1. **`TokenRosaModule`**:
   - **Движок автомата**: использует скомпилированное расширение `rosa_soft.RosaSam(num_heads=1, symbol_bits=16)` (C++20, `USE_CUDA=0`) и потокобезопасный резервный `_FallbackSuffixAutomaton` на CPU (с независимым состоянием на каждый элемент батча `b`).
   - **Журнал отмен (`undo-log`)**: перед записью чанка `checkpoint(chunk_tag)` фиксирует длину истории токенов, число состояний и указатель `last` (до `max_undo_chunks=32`), что позволяет мгновенно откатить автомат методом `rollback_session(chunk_tag)`.
   - **Проекция и вентиль**: предсказанный токен отображается через `rosa_embed(vocab_size, 128)` с жёстким клиппингом `clamp(-4.0, 4.0)` (`deepembed_clamp=4.0`) и проецируется в `hidden_size=2048`. Вентиль зависит от длины совпадения $L_{\text{match}}$:
     $$\text{gate} = \sigma\big(\text{len\_gain} \cdot \ln(1 + L_{\text{match}}) + \text{len\_bias}\big) \cdot \mathbb{I}[L_{\text{match}} > 0]$$
     При $L_{\text{match}} = 0$ поправка к скрытому состоянию строго равна $0$.

2. **`DynamicSessionEngram`**:
   - **Хранилище в CPU RAM**: таблица `self.table` размером `[65536, 256]` в `bfloat16` (~32 МиБ). Хранится как обычный атрибут тензора на `cpu` (не `register_buffer`), чтобы вызов `.to("cuda")` не переносил таблицу в VRAM.
   - **8-головое хеширование без нормализации**: вычисляет полиномиальный хеш по биграммам/триграммам `(t_prev2, t_prev1, t_cur)` с 8 простыми мультипликативными солями. Приведение к нижнему регистру и NFKC **отключены** (`x != X`).
   - **Чтение/запись и откат**: прочитанные 8 слотов усредняются, проецируются через `read_proj` с клиппингом `[-12.0, 12.0]` (`key_clamp=12.0`) и добавляются с вентилем `tanh(gate)`. Запись выполняется EMA-обновлением (`0.5 * old + 0.5 * new`) в первый слот головы `0`. Для отката запоминается список затронутых слотов `_history_slots[chunk_tag]`, очищаемый методом `rollback_chunk(chunk_tag)`.

---

### 3.2. Семантический контур (`src/memory/semantic_contour.py`)
Работает на границе чанков по выходам зондов `r_all_layers` (`[B, 24, 8, 2048]`) и запросам `query_512` (`[B, 24, 512]`).

1. **`VRAMFifoBuffer`** (ровно **144 КиБ VRAM**):
   - Отбирает 9 целевых слоёв: `DEFAULT_SEMANTIC_LAYERS = (6, 8, 10, 12, 13, 15, 17, 19, 21)`.
   - Сжимает `r_all_layers` через `compress_proj(2048 -> 512)` и `slot_mixer(8 -> 4)` в форму `[B, 9, 4, 512]` (36 КиБ на чанк в BF16).
   - Хранит последние `max_chunks=4` чанков в буфере `fifo_vram` размером `[4, 9, 4, 512]` в `bfloat16` (`4 * 9 * 4 * 512 * 2 = 147,456` байт = **144.00 КиБ**).
   - При чтении для `KV_bus` предыдущие чанки (до 3) берутся из `fifo_vram` (detached), а текущий чанк передаётся напрямую из `encoded[0:1, layer_idx]`, чтобы сохранять граф градиентов для обучения `compress_proj` и `slot_mixer`.
   - При переполнении 4-чанкного окна самый старый срез вытесняется в CPU-архив `M+`.

2. **`LatentArchiveMemDefrag` (CPU-архив `M+`)**:
   - **Хранение на CPU**: хранит вытесненные срезы `[9, 4, 512]` (BF16) в списке `chunks_cpu` (лимит `max_archive_chunks=8192`), их ключи `[128]` (`float32`), теги чанков `chunk_tags`, оценки важности `importance_scores` (норма среза) и флаги `tombstones`.
   - **Ко-обученный MLP-ретривер**: `key_mlp(512 -> 256 -> 128)` и `query_mlp(512 -> 256 -> 128)` с активацией `SiLU` выбирают топ-$K = 16$ наиболее релевантных фрагментов по скалярному произведению.
   - **Age Embedding**: к выбранным фрагментам добавляется эмбеддинг относительного возраста `age_embed(64, 512)` по логарифмической шкале $\min(63, \lfloor 4 \log_2(\text{age} + 1) \rfloor)$.
   - **Когерентное вытеснение (`MemDefrag`)**: при превышении `max_archive_chunks` удаляет все `tombstone`-записи и оставляет 90% наиболее важных фрагментов по `importance_scores[i] + 0.01 * i`.
   - **Логический откат**: `tombstone_from_tag(chunk_tag)` помечает все записи с `tag >= chunk_tag` как неактивные без физического сдвига памяти.

---

### 3.3. Трёхбарьерный контур стабилизации (`src/memory/stabilization_contour.py`)

1. **Барьер 1 — `LarimarEpisodicMemory` + `ShadowLedger`**:
   - Поддерживает ассоциативную матрицу `M_ep` (`[512, 512]`) и ковариационную матрицу `C_ep` (`[512, 512]`, инициализация `reg_eps * I`).
   - **Одношаговая запись / стирание**: `write_or_erase(key, val, g_write=±1.0)` обновляет $C_{\text{ep}} \leftarrow C_{\text{ep}} + g_{\text{write}} k k^\top$ и $M_{\text{ep}} \leftarrow M_{\text{ep}} + g_{\text{write}} v k^\top$ без `backprop`.
   - **Чтение слотов**: вычисляет `read_vec` через диагонально-регуляризованный запрос и `M_ep.detach().clone()` (что исключает конфликт версий autograd при последующем in-place обновлении) и проецирует его через `slot_proj` в `[B, 4, 512]`.
   - **Детектор тупиков (`detect_dead_end`)**: отслеживает стагнацию энтропии на последних 3 шагах (при `entropy > 3.0`) и сигнал классификатора `isd_head` (`isd_prob > 0.90`). При срабатывании запускает откат через `rollback_from_ledger` (`g_write = -1.0`).

2. **Барьер 2 — `GatedKalmaNetOrthogonalizer`**:
   - Онлайн-предобусловливание сессионных ключей `sess_kv` по тождеству Вудбери в `float32` над матрицей $R^{-1} \in \mathbb{R}^{512 \times 512}$ (`decay=0.95`, `ridge_lambda=0.1`).
   - Подавляет паразитные резонансы повторяющихся направлений в Cross-Attention. Имеет защиту от численного дрейфа (автосброс при $\|R^{-1}\| > 10^4$ или `NaN`) и использует `.detach().float().clone()` перед умножением для безопасности `autograd`.

3. **Барьер 3 — `CoveragePenalty`**:
   - Накапливает экспоненциально затухающий (`decay=0.9`) след внимания к историческим слотам сессии `coverage_counts` и формирует отрицательное смещение логитов `-|penalty_scale| * coverage_counts.detach().clone()` (передаётся в `attn_mask` при вызове `MultiheadAttention`), предотвращая зацикливание внимания на одних и тех же слотах памяти.

---

### 3.4. Оркестратор `MultiContourMemoryBus` (`src/memory/memory_bus.py`)
Объединяет все три контура и предоставляет 3 главных интерфейса:
1. `apply_symbolic_step(hidden, token_ids)` — вызывается на слое `i == 2` RWKV-7.
2. `build_session_kv_and_update(r_all_layers, query_q, last_entropy)` — вызывается на границе чанка перед `KnowledgeBankCrossAttention`: проверяет триггер тупика, обновляет/опрашивает `SemanticMemoryContour` и `LarimarEpisodicMemory`, прогоняет через `GatedKalmaNetOrthogonalizer`, добавляет `source_type_embed(1)` и возвращает `session_kv` формы `[B, M_sess, 512]`.
3. `atomic_rollback(target_chunk_tag)` — выполняет строгий 4-шаговый откат:
   1. Вычитание эпизодов в `Larimar` по `ShadowLedger`.
   2. Откат графа состояний автомата `ROSA` по `undo-log`.
   3. `Tombstone`-маскирование слотов в архиве `M+`.
   4. Очистка затронутых N-грамм в `DynamicSessionEngram`.

---

## 4. Пайплайн обучения памяти (`phase2_memory`)

Для настройки механизмов памяти поверх уже выровненных адаптеров Фазы 2 создан специализированный контур обучения:
- **Файлы**: [src/phase2_memory_module.py](file:///E:/FirstProj/RWKV_Extended/src/phase2_memory_module.py), [train_phase2_memory.py](file:///E:/FirstProj/RWKV_Extended/train_phase2_memory.py).
- **Инициализация и заморозка**:
  - Загружаются `K2-Horizon (0.9B)`, `RWKV-7 (1.5B)` и веса 5 адаптеров из чекпоинта Фазы 2 (`phase2_adapter_step_02750.pt`).
  - Базовые модели и все 5 адаптеров Фазы 2 **полностью замораживаются** (`3.7B` параметров).
  - Обучаются **только** параметры `MultiContourMemoryBus` (**`12,224,549`** параметров).
- **Устойчивость в `bfloat16`**: скалярные вентили памяти (`rosa.len_gain`, `rosa.len_bias`, `engram.gate`, `coverage.penalty_scale`) переводятся в `float32` в `on_fit_start` и получают `5x` скорость обучения в `AdamW` для предотвращения ULP-залипания.
- **Профиль ресурсов (RTX 3060 12 ГБ)**: при `batch_size=4`, `accumulate=8`, окне 512 токенов (4 чанка TBPTT) на `NuminaMath-CoT` фактическое потребление составляет **`~7.24 GB VRAM`** и **`~9.4 GB RAM`**.
- **Чекпоинтинг**: `Phase2MemoryCheckpointCallback` сохраняет самодостаточные чекпоинты (замороженные адаптеры Фазы 2 + обученная `memory_bus`) в `checkpoints/phase2_memory/`.
