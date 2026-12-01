# Техническое руководство по реализации Фазы 3: Co-Adaptation через GRPO с оценщиком K2-Horizon (0.9B) на RTX 3060 (12 ГБ)

Данная инструкция описывает полный цикл перевода обучения в **Фазу 3 (Co-Adaptation)** с применением **GRPO (Group Relative Policy Optimization)**, использованием замороженной модели **K2-Horizon (0.9B)** в тройной роли (банк памяти, референсная политика $\pi_{\text{ref}}$ и **LLM-оценщик / Verifier** для текстовых ответов), а также интеграцией 6 математических датасетов (EN + RU).

---

## 1. Архитектурная концепция и тройная роль `K2-Horizon (0.9B)`

В Фазе 3 ядро `RWKV-7 (1.5B)` размораживается и обучается совместно с адаптерами (`39.06M`) и шиной памяти `memory_bus` (`12.22M`).

Поскольку **K2-Horizon (0.9B)** уже загружена в видеопамять в `BF16` (`~1.75 GiB`) и заморожена, мы используем её без дополнительных затрат VRAM сразу в **трех ролях**:
1. **Банк знаний и эпизодическая память (Context Encoder):** кодирует условие задачи и формирует KV-представления для кросс-внимания (`Perceiver` $\rightarrow$ `Cross-Attn` $\rightarrow$ $\Delta S_l$) и контуров памяти (`ROSA`, `Engram`, `M+`, `Larimar`).
2. **LLM-as-a-Judge (Модель-оценщик на этапе вычисления Reward):** так как в большинстве датасетов (`orca-math-ru`, `Math_8K`, `math_grpo`) эталон дан в виде текста или сложного выражения, `K2-Horizon (0.9B)` в режиме `torch.no_grad()` сравнивает ответ кандидата из `<answer>...</answer>` с эталонным текстом/решением и выносит вердикт (совпадает / не совпадает по смыслу и итоговому результату).
3. **Опорная политика ($\pi_{\text{ref}}$) для KL-регуляризации:** для расчета штрафа за деградацию языка вместо загрузки второй копии `RWKV-7` (`+3 GiB`) используется прогон `RWKV-7` с отключенной инъекцией $\Delta S_l \equiv 0$ (или сравнение лог-вероятностей с `K2-Horizon 0.9B`).

---

## 2. Жесткий бюджет памяти RTX 3060 (12 ГБ)

Обучение GRPO требует генерации группы из $G$ ответов на один промпт. Чтобы уложиться в безопасный потолок **$\le 10.2\text{ GiB}$** на RTX 3060 (12 ГБ), применяются следующие настройки:

| Компонент / Параметр | Настройка для RTX 3060 | Потребление VRAM / Эффект |
| :--- | :--- | :--- |
| **Веса `RWKV-7 (1.5B)`** | Только `BF16` (**без FP32 мастер-весов**) | `~2.95 GiB` (экономия `5.8 GiB`) |
| **Веса `K2-Horizon (0.9B)`** | Заморожены, `BF16`, `eval()` | `~1.75 GiB` (память + Judge) |
| **Адаптеры + `memory_bus`** | Мастер-веса в `FP32` (`~51.3M` пар.) | `~0.20 GiB` |
| **Оптимизатор** | `bnb.optim.AdamW8bit` | `~3.10 GiB` (вместо `12+ GiB`) |
| **Gradient Checkpointing** | Обязательно `True` для блоков `RWKV-7` | Снижает пик активаций в 3–4 раза |
| **Размер группы GRPO ($G$)** | $G = 4$ (компромисс дисперсии и VRAM) | Генерация батчем $B_{\text{gen}} = 4$ |
| **Микробатч обучения ($B_{\text{train}}$)** | $B_{\text{train}} = 1$ или $2$ с `grad_accum = 16` | Эффективный батч = `32` траектории |
| **Максимальная длина окна** | `prompt_len = 256`, `max_new_tokens = 512` | Итого `768` токенов на траекторию |

> **Память при генерации и оценке:**
> 1. На этапе генерации $G=4$ кандидатов `RWKV-7` работает в рекуррентном режиме ($O(1)$ памяти по длине — KV-кэш отсутствует).
> 2. После завершения генерации `RWKV-7` не держит граф активаций; `K2-Horizon (0.9B)` прогоняет короткие промпты оценки батчем размера $G=4$ (`max_new_tokens = 16`), что занимает менее `0.2 GiB` KV-кэша.
> 3. Только после получения оценок выполняется backward-проход `RWKV-7` в чанковом режиме (`chunk_size = 128`) с `gradient_checkpointing`.

---

## 3. Унификация и маппинг 6 датасетов

Все 6 датасетов приводятся к единому контракту данных. Поскольку у нас есть **LLM-оценщик (`K2-Horizon`)**, нам не нужно отбрасывать текстовые ответы — мы сохраняем оба представления эталона:

```python
{
    "prompt": list[dict],     # [{"role": "system", ...}, {"role": "user", ...}]
    "reference_text": str,    # Полный текстовый эталон ответа (для LLM-Judge)
    "exact_target": str|None, # Явное число/формула, если есть (для быстрого Verifier)
    "eval_mode": str,         # "exact_or_judge" или "judge_primary"
    "lang": str,              # "en" или "ru"
    "source": str             # Имя датасета для балансировки сэмплирования
}
```

### Единый системный промпт
* **EN:** `"A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>"`
* **RU:** `"Диалог между Пользователем и Ассистентом. Пользователь задает вопрос, а Ассистент решает его. Ассистент сначала записывает ход рассуждений внутри тегов <think> </think>, а затем дает финальный ответ внутри тегов <answer> </answer>, например: <think> ход рассуждений </think><answer> финальный ответ </answer>"`

### Правила парсинга каждого датасета

1. **`AlistairPullen/gsm8k-grpo-format` (EN, вес: `0.20`, `eval_mode="exact"`)**
   * `prompt`: берется напрямую из поля `prompt`.
   * `exact_target`: поле `ground_truth` (строго числовой ответ, например `"60"`).
   * `reference_text`: поле `ground_truth`.

2. **`Dongwei/Math_8K_for_GRPO` (EN, вес: `0.20`, `eval_mode="exact_or_judge"`)**
   * `prompt`: `problem` $\rightarrow$ в `user` сообщение.
   * `exact_target`: извлечение содержимого `\boxed{...}` из поля `solution` (если есть).
   * `reference_text`: последние 2 предложения поля `solution` (содержат финальный вывод и ответ).

3. **`fhai50032/GRPO-SFT-2.5k` (EN, вес: `0.15`, `eval_mode="judge_primary"`)**
   * `prompt`: `input` $\rightarrow$ в `user` сообщение.
   * `exact_target`: `None` (так как `correct_answer` часто представлен в виде текста).
   * `reference_text`: поле `correct_answer`.
   * *Совет:* поле `thinking` можно использовать для короткого SFT-разогрева (100 шагов) перед стартом GRPO, чтобы закрепить формат `<think>...</think><answer>...</answer>`.

4. **`m-gopichand/math_grpo` (EN, вес: `0.15`, `eval_mode="exact_or_judge"`)**
   * `prompt`: `Questions` $\rightarrow$ в `user` сообщение.
   * `exact_target`: поле `Answers` (символьное выражение, например `"c**(-303/20)"`).
   * `reference_text`: поле `Answers` + финальное предложение из `Approach`.

5. **`IgnatM/minerva_math_ru` (RU, вес: `0.15`, `eval_mode="exact_or_judge"`)**
   * `prompt`: текст задачи $\rightarrow$ в `user` сообщение (с RU системным промптом).
   * `exact_target`: содержимое `\boxed{...}` (например `"2"`).
   * `reference_text`: полный текст решения/ответа из датасета.

6. **`d0rj/orca-math-word-problems-200k-ru` (RU, вес: `0.15`, `eval_mode="judge_primary"`)**
   * `prompt`: поле `question` $\rightarrow$ в `user` сообщение (с RU системным промптом).
   * `exact_target`: `None` (так как ответ дается полным предложением: *"Если Чонгук на 5-м месте, то быстрее его пересекли финишную черту 4 человека."*).
   * `reference_text`: поле `answer` целиком — оценивается напрямую через **LLM-Judge (`K2-Horizon 0.9B`)**.

---

## 4. Гибридный конвейер наград (Deterministic Verifier + LLM-Judge K2-0.9B)

Для каждого из $G=4$ сгенерированных ответов $o_i$ вычисляется итоговая награда $R(o_i) = R_{\text{format}}(o_i) + R_{\text{acc}}(o_i)$:

### Шаг 1. Награда за формат ($R_{\text{format}} \in [0.0, 0.2]$)
* `+0.1` за корректную пару `<think>...</think>` длиной не менее 15 токенов.
* `+0.1` за корректную пару `<answer>...</answer>` в конце генерации.
* Извлекается текст кандидата `pred_answer` из `<answer>...</answer>` (если тега нет, берется последний абзац или `\boxed{...}`, но бонус `+0.1` не начисляется).

### Шаг 2. Быстрый детерминированный верификатор (для `exact_target != None`)
Если у примера есть явный `exact_target` (число или формула):
1. Проверка точного совпадения после нормализации (удаление пробелов, знаков `$`, единиц измерения).
2. Числовая проверка $|y_{\text{pred}} - y_{\text{gt}}| < 10^{-4}$ (с поддержкой дробей `3/4` = `0.75`).
3. Символьная проверка через `sympy.simplify(pred - gt) == 0` (для `m-gopichand/math_grpo`).
*Если совпадение подтверждено $\rightarrow$ сразу ставим $R_{\text{acc}} = 1.0$, не тратя время на вызов LLM-Judge.*

### Шаг 3. Оценка через `K2-Horizon (0.9B)` (LLM-as-a-Judge)
Если `exact_target is None` (текстовый ответ в `orca-math-ru`, `GRPO-SFT-2.5k`) или строгий парсер не смог однозначно распарсить выражение, запускается **K2-Horizon (0.9B)** с `temperature = 0.0` (`greedy decoding`, `max_new_tokens = 12`).

**Шаблон промпта для `K2-Horizon (0.9B)` (строгий и короткий, чтобы 0.9B модель не ошибалась):**
```text
You are a strict math grading assistant. Compare the Student Answer with the Reference Answer for the given Question.
Ignore differences in wording, language (Russian/English), or formatting (e.g., "4 people" vs "4", "0.5" vs "1/2").
If the Student Answer gives the exact same final result as the Reference Answer, output ONLY: VERDICT: YES
Otherwise, output ONLY: VERDICT: NO

Question: {question_text}
Reference Answer: {reference_text}
Student Answer: {pred_answer}
VERDICT:
```

**Правила парсинга вердикта `K2-Horizon`:**
* Если в сгенерированных 12 токенах присутствует `YES` $\rightarrow$ $R_{\text{acc}} = 1.0$.
* Если присутствует `NO` $\rightarrow$ $R_{\text{acc}} = 0.0$.
* **Защита от взлома судьи (Reward Hacking Protection):**
  1. В `Student Answer` передается **только** содержимое тега `<answer>...</answer>` (обрезанное до 120 символов), а не `<think>...</think>`, чтобы модель не пыталась «уговорить» 0.9B-судью внутри рассуждений.
  2. Если `pred_answer` пустой или копирует текст вопроса, $R_{\text{acc}} = 0.0$ без вызова судьи.

---

## 5. Математика шага GRPO и защита от деградации

Для группы из $G=4$ ответов $\{o_1, o_2, o_3, o_4\}$ на один запрос $q$:

1. **Нормализация преимущества (Group Relative Advantage):**
   $$A_i = \frac{R_i - \text{mean}(\{R_1, \dots, R_G\})}{\text{std}(\{R_1, \dots, R_G\}) + 10^{-8}}$$
   *(Если все 4 ответа получили одинаковую награду, $\text{std} = 0$, такой батч пропускается без backward-прохода).*

2. **Целевая функция GRPO с KL-регуляризацией:**
   $$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left[ \min\left( r_{i,t}(\theta) A_i, \, \text{clip}(r_{i,t}(\theta), 1 - \epsilon, 1 + \epsilon) A_i \right) - \beta \, D_{\text{KL}}\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right) \right]$$
   где:
   * $\epsilon = 0.2$,
   * $\beta = 0.02$ (штраф за отклонение от базового распределения — не дает модели ломать русский/английский язык ради обмана 0.9B-оценщика),
   * $\pi_{\text{ref}}$ вычисляется без дополнительной модели: прогон через `RWKV-7` с принудительно обнуленной инъекцией $\Delta S_l \equiv 0$ (или с замороженными начальными адаптерами).

3. **Дифференцированный Learning Rate и Modality Dropout:**
   * Группа параметров 1 (`adapters` + `memory_bus`, FP32): `lr = 1e-4`.
   * Группа параметров 2 (`rwkv7` блоки, BF16): `lr = 1e-5` (строго в 10 раз меньше).
   * **Modality Dropout = `0.15`:** в 15% групп при генерации и обучении $\Delta S_l$ обнуляется. Это заставляет `RWKV-7` сохранять способность решать задачи автономно, а в остальных 85% случаев — активно использовать инъекции `K2-Horizon` и контуры памяти.

---

## 6. Чек-лист доработок файла `train_phase3.py`

Перед запуском обучения в `train_phase3.py` необходимо реализовать следующие 6 пунктов:

- [ ] **1. Инициализация весов `RWKV-7`:** вызвать `load_rwkv7_from_safetensors(...)` при создании `RWKV7aLM`.
- [ ] **2. Загрузка чекпоинта Фазы 2.5:** включить `enable_memory_bus=True` и загрузить словари весов из актуального `phase2_5_*.pt` (`memory_probes`, `query_proj`, `perceiver`, `cross_attn`, `state_reinjection`, `memory_bus`).
- [ ] **3. Конфигурация памяти под RTX 3060:**
  - Веса `RWKV-7` перевести в `torch.bfloat16` (без FP32 мастер-весов).
  - Включить `gradient_checkpointing` во всех слоях `RWKV-7`.
  - Подключить `bitsandbytes.optim.AdamW8bit` с двумя группами `lr` (`1e-4` и `1e-5`).
- [ ] **4. Модуль `K2JudgeVerifier`:** реализовать гибридный оценщик (Regex/SymPy для точных ответов + батчевый промпт-оценщик через уже загруженную `K2-Horizon 0.9B` для текстовых ответов).
- [ ] **5. Генератор роллаутов GRPO:** батчевая генерация $G=4$ кандидатов с температурой `T = 0.8`, `top_p = 0.95`, остановкой по `</answer>` и последующим чанковым расчетом лог-вероятностей.
- [ ] **6. Научный контроль и логирование:**
  - Логировать в TensorBoard и `progress.md`: `reward/total`, `reward/accuracy`, `reward/format`, `judge/yes_rate`, `kl_div`, `completion_length`.
  - Раз в 200 шагов запускать контрольную валидацию в двух режимах: с `Modality Dropout = 1.0` ($\Delta S_l \equiv 0$) и **Shuffle-Bank** (перемешанные выходы банка между примерами), чтобы фиксировать чистый прирост от банка `K2-Horizon`.
```

Инструкция обновлена с учетом текстовых эталонов и роли **K2-Horizon (0.9B)** как LLM-оценщика. Можем переходить к пошаговой переработке кода `train_phase3.py` (начиная с загрузчика весов Фазы 2.5, унифицированного датасета и класса `K2JudgeVerifier`), если вы пришлете текущий код файла или укажете нужные пути.