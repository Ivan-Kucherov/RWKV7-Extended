# Документация проекта RWKV-Extended (RWKV7 + K2-Horizon Hybrid)

Репозиторий реализует гибридную нейросетевую архитектуру, объединяющую рекуррентную модель с линейной сложностью внимания по длине последовательности (**RWKV-7 "Goose" 1.5B**) и плотный трансформер в качестве банка параметрических знаний (**K2-Horizon 0.9B**).

Архитектура оптимизирована для запуска, выравнивания и обучения на одной видеокарте потребительского класса **NVIDIA GeForce RTX 3060 12 ГБ**.

---

## Навигация по документации

1. [Обзор архитектуры и адаптеров](file:///E:/FirstProj/RWKV_Extended/docs/architecture_overview.md)
   - Принцип разделения ролей: рекуррентный контекст против параметрического банка знаний
   - Детальный разбор 5 обучаемых адаптеров (38.74 млн параметров)
   - Математика низкоранговой факторизации реинжекции состояния ($r=4$)
   - Механизм гейтирования с нулевой инициализацией $\alpha_l = 0$

2. [Фаза 1: Выравнивание софт-промпта (Soft-Prompt Alignment)](file:///E:/FirstProj/RWKV_Extended/docs/phase1_soft_prompt_alignment.md)
   - Односторонний проектор ассоциативной памяти: $S_l \to E^{(c)}$ (8 токенов)
   - Датасет `math_rewrite_dataset` (3.75 млн примеров)
   - Проблема перенасыщения нормы эмбеддингов и решение с калиброванным RMSNorm ($\text{scale} \approx 0.0237$)
   - Итоги и чекпоинт `checkpoints/phase1/phase1_adapter_best_v1.pt` (Loss = 0.13007)

3. [Фаза 2: Выравнивание адаптеров и реинжекция знаний (Adapter Alignment)](file:///E:/FirstProj/RWKV_Extended/docs/phase2_adapter_alignment.md)
   - Двусторонний замкнутый цикл: $S_l \to Q_l \to \text{Bank} \to Z_l \to \Delta S_l$
   - Схема Truncated BPTT на 512 токенов с рандомизацией первого чанка $C_0 \sim \text{Uniform}(32, 128)$
   - Препроцессинг датасета `NuminaMath-CoT` в бинарный Memmap `uint16` (316 757 CoT-цепочек)
   - Функция потерь: авторегрессионный Cross-Entropy + регуляризатор нормы Фробениуса $\beta \cdot L_{\text{norm}}$
   - Динамика сходимости и раскрытия вентилей памяти $\tanh(\alpha_l)$

4. [Фаза 3: План оптимизации рассуждений (Reasoning Alignment & ORPO)](file:///E:/FirstProj/RWKV_Extended/docs/phase3_rl_orpo_plan.md)
   - Финальная доводка качества математического вывода
   - Метрики Pass@1 на бенчмарках AIME, GSM8K и MATH
   - Методология preference learning (ORPO / DPO) для сложных цепочек мысли


5. [Устранение затухания памяти RWKV-7 и отчет о разработке приложения](file:///E:/FirstProj/RWKV_Extended/docs/rwkv7_cuda_decay_fix_and_app_report.md)
   - Физика бага стирания матрицы памяти $S_l$ из-за паддинга в Ampere CUDA ядре
   - Исправление логики вызова ядра: `(T % CHUNK_LEN == 0)` для батчей против точного рекуррентного инференса `rwkv7_pytorch_forward`
   - Шаблоны генерации с тегами `<think></think>` для RWKV-7 G1k
   - Свип и калибровка множителя вентилей памяти ($g \in [0.0, 0.2]$)

6. [Архитектурный план и дизайн CLI / Web Studio](file:///E:/FirstProj/RWKV_Extended/docs/app/architecture_plan.md)
   - Архитектура Clean Architecture: Engine, Sessions, API, UI
   - CPU-оффлоад банка знаний K2-Horizon для удержания VRAM < 7.5 GiB
   - Server-Sent Events (SSE) стриминг токенов и телеметрии в реальном времени
   - OpenAI-совместимый эндпоинт `/v1/chat/completions`

7. [Релиз v0.1: описание функционала и структуры проекта](file:///E:/FirstProj/RWKV_Extended/docs/v0.1_release_notes.md)
   - Истинные рекуррентные сессии $O(1)$ с сохранением состояний в `app_data/states/*.pt`
   - Переключатель ризонинга (`<think>`), подсветка чанков банка знаний, KaTeX + Markdown
   - Упорядоченная структура директорий (`tests/`, `scripts/data/`, `app/`)

8. [Полное описание архитектуры версии v0.1](file:///E:/FirstProj/RWKV_Extended/docs/architecture_v0.1_full.md)
   - Подробная спецификация всех 5 адаптеров (~38.74M параметров), нормализации (`RMSNorm` + `L2`), гейтов в `fp32`
   - Оптимизации инференса (`T % 16 == 0`, `kv_state` в `float32`, CUDA Graph `77.20 tok/s`) и обучения (TBPTT, Gradient Checkpointing, сдвиг `+1`)
   - Сводка результатов бенчмарков `MathArena/aime_2026` и `Simple Test`
   
   https://huggingface.co/XOPC/RWKV7-Extended-1.5B-v2.0

---

## Структура репозитория

```
RWKV_Extended/
├── app/                      # Модульное клиент-серверное приложение
│   ├── api/                  # FastAPI сервер (REST, SSE, OpenAI совместимость)
│   ├── engine/               # Движки инференса (HybridProductionEngine, MockHybridEngine)
│   ├── sessions/             # Персистентный менеджер диалоговых сессий (JSON)
│   ├── web/                  # Web Studio GUI (HTML5, CSS3, JS, визуализация 24 слоев)
│   └── cli.py                # Полнофункциональный консольный терминал на Rich
├── checkpoints/              # Чекпоинты адаптеров
│   ├── phase1/               # phase1_adapter_best_v1.pt (Loss 0.130, 10.33M)
│   └── phase2/               # phase2_adapter_best.pt (38.74M)
├── docs/                     # Полная документация проекта
│   └── app/                  # Документация и спецификация приложения
├── logs/                     # Логи TensorBoard
├── rwkv_cuda/                # Нативные CUDA ядра для параллельного скана RWKV-7
├── src/                      # Модульная реализация обучения
├── model.py                  # Главная модель: RWKV-7, K2-Horizon, HybridRWKV7
├── test_cli_commands.py      # Интеграционный тест CLI
├── test_api_endpoints.py     # Интеграционный тест API сервера
├── compare_step_by_step.py   # Верификация логитов с эталоном HuggingFace
└── test_gate_sweep.py        # Свип множителя вентилей памяти
```
