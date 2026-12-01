# =============================================================================
# УНИФИЦИРОВАННЫЙ ДАТАСЕТ ФАЗЫ 3 (GRPO + SFT WARMUP)
# =============================================================================
import json
import random
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd
from torch.utils.data import IterableDataset


DEFAULT_SOURCE_WEIGHTS: Dict[str, float] = {
    "dm_train-easy": 0.15,
    "dm_train-medium": 0.15,
    "gsm8k_grpo": 0.15,
    "math_8k": 0.15,
    "grpo_sft_2_5k": 0.15,
    "math_grpo": 0.15,
    "minerva_math_ru": 0.125,
    "orca_math_ru": 0.125,
    "openmath_instruct_2": 0.15,
}


MODERN_SYSTEM_PROMPTS_EN = [
    "You are a helpful reasoning assistant. Think step by step inside <think>...</think>, then write the final answer concisely after </think> (for math use \\boxed{answer}).",
    "Solve the user's request carefully. Put your reasoning inside <think>...</think>. After </think>, provide only the final answer as Answer: ... or \\boxed{...}.",
    "Think through the problem step by step inside <think>...</think>. Once finished, close </think> and state the final result clearly.",
]

MODERN_SYSTEM_PROMPTS_RU = [
    "Ты — внимательный ассистент для рассуждений. Думай шаг за шагом внутри <think>...</think>, а сразу после </think> кратко напиши итоговый ответ (для математики используй \\boxed{ответ}).",
    "Реши задачу аккуратно. Запиши ход рассуждений внутри <think>...</think>, затем закрой </think> и укажи финальный ответ в формате Ответ: ... или \\boxed{...}.",
    "Проведи пошаговое рассуждение внутри <think>...</think>. После тега </think> дай чёткий окончательный ответ.",
]


def format_chat_prompt(messages: List[Dict[str, str]], lang: Optional[str] = None) -> str:
    """
    Форматирует список сообщений [{"role": "system"|"user", "content": ...}]
    в текстовый промпт под современный формат с открытым <think> и вариативным system-промптом.
    """
    user_parts: List[str] = []
    for m in messages:
        role = m.get("role", "")
        content = str(m.get("content", "")).strip()
        if role == "user" and content:
            user_parts.append(content)
    question = "\n".join(user_parts)
    is_ru = (lang == "ru") or any("а" <= ch.lower() <= "я" or ch in "ёЁ" for ch in question)
    sys_msg = random.choice(MODERN_SYSTEM_PROMPTS_RU if is_ru else MODERN_SYSTEM_PROMPTS_EN)
    return f"System: {sys_msg}\n\nUser: {question}\n\nAssistant: <think>\n"


class Phase3GRPODataset(IterableDataset):
    """
    Потоковый сбалансированный датасет Фазы 3 для GRPO.
    Поддерживает взвешенное сэмплирование по 6 источникам и детерминированный seed.
    """
    def __init__(
        self,
        parquet_path: str = r"G:\datasets\phase3_grpo\phase3_unified.parquet",
        source_weights: Optional[Dict[str, float]] = None,
        seed: int = 42,
        start_step: int = 0,
    ):
        super().__init__()
        self.parquet_path = parquet_path
        self.source_weights = dict(source_weights or DEFAULT_SOURCE_WEIGHTS)
        self.seed = int(seed)
        self.start_step = max(0, int(start_step))

        df = pd.read_parquet(parquet_path)
        self.buckets: Dict[str, List[Dict[str, Any]]] = {}
        for src, grp in df.groupby("source", sort=True):
            self.buckets[str(src)] = grp.to_dict(orient="records")

        self.active_sources = [s for s in sorted(self.buckets.keys()) if len(self.buckets[s]) > 0]
        if not self.active_sources:
            raise ValueError(f"Пустой датасет Фазы 3: {parquet_path}")
        self.weights = [self.source_weights.get(s, 0.1) for s in self.active_sources]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        rng = random.Random(self.seed)
        # Перемешиваем каждый бакет детерминированно
        shuffled: Dict[str, List[Dict[str, Any]]] = {}
        cursors: Dict[str, int] = {}
        for s in self.active_sources:
            items = list(self.buckets[s])
            rng.shuffle(items)
            shuffled[s] = items
            cursors[s] = 0

        # Пропуск пройденных шагов при resume
        for _ in range(self.start_step):
            src = rng.choices(self.active_sources, weights=self.weights, k=1)[0]
            cursors[src] = (cursors[src] + 1) % len(shuffled[src])

        while True:
            src = rng.choices(self.active_sources, weights=self.weights, k=1)[0]
            idx = cursors[src]
            cursors[src] = (idx + 1) % len(shuffled[src])
            if cursors[src] == 0:
                rng.shuffle(shuffled[src])
            rec = shuffled[src][idx]
            msgs = json.loads(rec["prompt"]) if isinstance(rec["prompt"], str) else rec["prompt"]
            user_q = ""
            for m in msgs:
                if isinstance(m, dict) and m.get("role") == "user":
                    user_q = str(m.get("content", "")).strip()
            exact = rec.get("exact_target", None)
            if exact is not None and (pd.isna(exact) or str(exact).strip() == ""):
                exact = None
            else:
                exact = str(exact).strip()
            yield {
                "prompt_text": format_chat_prompt(msgs, lang=str(rec.get("lang", ""))),
                "question_text": user_q,
                "reference_text": str(rec.get("reference_text", "")).strip(),
                "exact_target": exact,
                "eval_mode": str(rec.get("eval_mode", "exact_or_judge")),
                "lang": str(rec.get("lang", "en")),
                "source": str(rec.get("source", src)),
            }
