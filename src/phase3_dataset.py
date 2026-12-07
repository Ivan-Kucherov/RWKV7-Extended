# src\phase3_dataset.py
# phase3_dataset.py
# =============================================================================
# УНИФИЦИРОВАННЫЙ ДАТАСЕТ ФАЗЫ 3 (GRPO): UNIFIED MATH + MATH DRILL + BABILONG
# Строгий детерминированный сплит train [:80%] / eval [80%:] по каждому source
# (100% совпадение с границей holdout в benchmarks/eval_phase2_v2.py -> 0% утечки)
# =============================================================================
import os
import re
import json
import random
from typing import Any, Dict, Iterator, List, Optional, Set

import numpy as np
import pandas as pd
from torch.utils.data import IterableDataset
from src.tool_sandbox import TOOLS_DECLARATION_JSON


DEFAULT_SOURCE_WEIGHTS: Dict[str, float] = {
    # Базовые математические и рассуждающие задачи
    "dm_train-easy": 0.12,
    "dm_train-medium": 0.14,
    "gsm8k_grpo": 0.14,
    "math_8k": 0.16,
    "grpo_sft_2_5k": 0.12,
    "math_grpo": 0.14,
    "minerva_math_ru": 0.14,
    "orca_math_ru": 0.12,
    "openmath_instruct_2": 0.16,
    # 5 категорий Math Drill (суммарно ~40% при стандартном миксе)
    "drill_arith": 0.18,
    "drill_fractions": 0.18,
    "drill_vectors": 0.14,
    "drill_trig": 0.14,
    "drill_logs": 0.14,
}

CODE_LIKE_SOURCES = {"opencode", "cpp_code", "tir_math_hard", "code", "humaneval", "mbpp"}


MODERN_SYSTEM_PROMPTS_EN = [
    (
        "You are a mathematical reasoning assistant. Solve the problem step by step inside <think>...</think>.\n"
        "You have access to the following tools:\n"
        f"<tools>\n{TOOLS_DECLARATION_JSON}\n</tools>\n"
        "To run code, emit a tool call block in this exact format:\n"
        "<tool_call name=\"run_python\">\n# code here\nprint(result)\n</tool_call>\n"
        "Stop after </tool_call>. The environment will execute the code and append:\n"
        "<tool_response name=\"run_python\">\n<execution output>\n</tool_response>\n"
        "Do not use markdown code fences to call tools and never generate <tool_response> yourself. "
        "After </think>, write only the concise final answer inside \\boxed{answer}."
    ),
]

MODERN_SYSTEM_PROMPTS_RU = [
    (
        "Ты — ассистент для математических рассуждений. Решай задачу шаг за шагом внутри <think>...</think>.\n"
        "Тебе доступны следующие инструменты:\n"
        f"<tools>\n{TOOLS_DECLARATION_JSON}\n</tools>\n"
        "Чтобы выполнить код, используй строго следующий формат вызова:\n"
        "<tool_call name=\"run_python\">\n# твой код\nprint(result)\n</tool_call>\n"
        "Остановись после </tool_call>. Среда сама выполнит код и добавит блок:\n"
        "<tool_response name=\"run_python\">\n<результат выполнения>\n</tool_response>\n"
        "Не используй markdown-блоки кода для вызова инструментов и никогда не пиши <tool_response> сам. "
        "После </think> запиши только итоговый ответ в \\boxed{ответ}."
    ),
]

NO_TOOL_SYSTEM_PROMPTS_EN = [
    (
        "You are a mathematical reasoning assistant. Solve the problem step by step inside <think>...</think>. "
        "After </think>, write only the concise final answer inside \\boxed{answer}."
    ),
]

NO_TOOL_SYSTEM_PROMPTS_RU = [
    (
        "Ты — ассистент для математических рассуждений. Решай задачу шаг за шагом внутри <think>...</think>. "
        "После </think> запиши только итоговый ответ в \\boxed{ответ}."
    ),
]



def _infer_exact_target_from_reference(ref_text: str) -> Optional[str]:
    """Консервативное извлечение числового exact_target из reference_text при exact_target=None."""
    s = (ref_text or "").strip()
    if not s:
        return None
    if len(s) <= 32 and re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?(?:/\d+)?", s):
        return s.replace(",", ".") if ("," in s and not re.search(r",\d{3}$", s)) else s
    pos = s.rfind("\\boxed{")
    if pos != -1:
        start = pos + len("\\boxed{")
        depth, j = 1, start
        while j < len(s) and depth > 0:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            cand = s[start : j - 1].strip()
            if cand and cand.lower() not in ("none", "nan", "null"):
                return cand
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not lines:
        return None
    last_line = lines[-1]
    if not re.search(r"[.\d!?]$", last_line) and len(lines) >= 2:
        return None
    concl_re = re.compile(
        r"(?:Таким образом|Следовательно|Итак|Ответ|Итого|Поэтому|Значит|Получается|Тогда|Therefore|Thus|So|Hence|Answer)\b",
        flags=re.IGNORECASE,
    )
    eq_nums = re.findall(r"=\s*([+-]?\d+(?:[.,]\d+)?)", s)
    last_eq_num = eq_nums[-1].replace(",", ".") if eq_nums else None
    if concl_re.search(last_line):
        sents = [p.strip() for p in re.split(r"(?<!\d)\.(?!\d)\s*", last_line) if p.strip()]
        last_sent = sents[-1] if sents else last_line
        nums_in_sent = [
            n.replace(",", ".")
            for n in re.findall(r"(?<![a-zA-Zа-яА-Я0-9_])([+-]?\d+(?:[.,]\d+)?)(?![a-zA-Zа-яА-Я0-9_])", last_sent)
        ]
        if len(nums_in_sent) == 1:
            if last_eq_num is None or nums_in_sent[0] == last_eq_num:
                return nums_in_sent[0]
        elif len(nums_in_sent) >= 2 and last_eq_num is not None and nums_in_sent[-1] == last_eq_num:
            return last_eq_num
    return None


def _norm_q_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _extract_user_question(prompt_field: Any) -> str:
    msgs = json.loads(prompt_field) if isinstance(prompt_field, str) else prompt_field
    if isinstance(msgs, list):
        parts = [str(m.get("content", "")).strip() for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        return "\n".join(p for p in parts if p)
    return str(prompt_field or "").strip()


def _sanitize_math_question(q: str) -> str:
    """Разделяет склеенные степени вида 2^23^34^4 -> 2^2 \cdot 3^3 \cdot 4^4 (не трогая 2^23)."""
    s = re.sub(r"(\d\^\d)(?=\d\^)", r"\1 \\cdot ", q)
    s = re.sub(r"(\d\^\{[^{}]+\})(?=\d\^)", r"\1 \\cdot ", s)
    return s


def format_chat_prompt(messages: List[Dict[str, str]], lang: Optional[str] = None, enable_tools: bool = False) -> str:
    user_parts: List[str] = []
    for m in messages:
        role = m.get("role", "")
        content = str(m.get("content", "")).strip()
        if role == "user" and content:
            user_parts.append(content)
    question = _sanitize_math_question("\n".join(user_parts))
    is_ru = (lang == "ru") or any("а" <= ch.lower() <= "я" or ch in "ёЁ" for ch in question)
    if enable_tools:
        pool = MODERN_SYSTEM_PROMPTS_RU if is_ru else MODERN_SYSTEM_PROMPTS_EN
    else:
        pool = NO_TOOL_SYSTEM_PROMPTS_RU if is_ru else NO_TOOL_SYSTEM_PROMPTS_EN
    sys_msg = random.choice(pool)
    return f"System: {sys_msg}\n\nUser: {question}\n\nAssistant: <think>\n"


class Phase3GRPODataset(IterableDataset):
    """
    Потоковый сбалансированный датасет Фазы 3 (GRPO):
      - Объединяет основной parquet + extra_parquets (например phase3_math_drill.parquet)
      - Гарантирует строгую изоляцию train/eval:
          split='train' -> строго первые (1 - eval_holdout_frac) строк каждого source
          split='eval'  -> строго последние eval_holdout_frac строк каждого source
      - Исключает любые кодовые источники (при enable_tools=False) и задачи из simple_test/tasks.json
    """
    def __init__(
        self,
        parquet_path: str = r"G:\datasets\phase3_grpo\phase3_unified.parquet",
        extra_parquets: Optional[List[str]] = None,
        source_weights: Optional[Dict[str, float]] = None,
        drill_weight_mult: float = 1.0,
        seed: int = 42,
        start_step: int = 0,
        split: str = "train",
        eval_holdout_frac: float = 0.20,
        exclude_tasks_json: Optional[str] = r"benchmarks\simple_test\tasks.json",
        exclude_sources: Optional[List[str]] = None,
        babilong_manifest: Optional[str] = None,
        babilong_tokens: Optional[str] = None,
        babilong_mask: Optional[str] = None,
        memory_mix_ratio: float = 0.0,
        tokenizer: Any = None,
        enable_tools: bool = False,
    ):
        super().__init__()
        self.parquet_path = parquet_path
        self.extra_parquets = [p for p in (extra_parquets or []) if p and os.path.exists(p)]
        self.source_weights = dict(source_weights or DEFAULT_SOURCE_WEIGHTS)
        self.drill_weight_mult = max(0.0, float(drill_weight_mult))
        self.seed = int(seed)
        self.start_step = max(0, int(start_step))
        self.split = str(split).lower()
        self.eval_holdout_frac = min(0.5, max(0.0, float(eval_holdout_frac)))
        self.enable_tools = bool(enable_tools)

        excluded_src_set: Set[str] = {s.strip() for s in (exclude_sources or []) if s.strip()}
        if not self.enable_tools:
            excluded_src_set |= CODE_LIKE_SOURCES

        # Запрещаем попадание задач из simple_test и simple_test_extended в train
        banned_q_keys: Set[str] = set()
        if self.split == "train":
            for ex_path in (exclude_tasks_json, r"benchmarks\simple_test_extended\tasks.json"):
                if ex_path and os.path.exists(ex_path):
                    try:
                        with open(ex_path, "r", encoding="utf-8") as f:
                            for item in json.load(f):
                                q_txt = item.get("problem") or item.get("question") or ""
                                if q_txt:
                                    banned_q_keys.add(_norm_q_key(q_txt))
                    except Exception:
                        pass

        # Загружаем и режем каждый parquet ПОСЛОЙНО по source строго ДО объединения/перемешивания,
        # чтобы срез [0 : 0.80] точно совпадал с анти-хвостом eval_phase2_v2.py (tail_start = int(len * 0.80))
        dfs_to_load = [parquet_path] + self.extra_parquets
        self.buckets: Dict[str, List[Dict[str, Any]]] = {}
        dropped_banned = 0

        for p_path in dfs_to_load:
            if not p_path or not os.path.exists(p_path):
                continue
            df_part = pd.read_parquet(p_path)
            for src, grp in df_part.groupby("source", sort=True):
                src_s = str(src)
                if src_s in excluded_src_set:
                    continue
                if src_s.startswith("drill_") and self.drill_weight_mult <= 0.0:
                    continue
                n_g = len(grp)
                if n_g == 0:
                    continue
                cut = int(n_g * (1.0 - self.eval_holdout_frac))
                if self.split == "train":
                    sub = grp.iloc[:cut] if cut > 0 else grp.iloc[:0]
                elif self.split == "eval":
                    sub = grp.iloc[cut:] if cut < n_g else grp.iloc[-1:]
                else:
                    sub = grp

                recs = sub.to_dict(orient="records")
                if banned_q_keys:
                    filtered = []
                    for r in recs:
                        qk = _norm_q_key(_extract_user_question(r.get("prompt", "")))
                        if qk in banned_q_keys:
                            dropped_banned += 1
                            continue
                        filtered.append(r)
                    recs = filtered

                if recs:
                    self.buckets.setdefault(src_s, []).extend(recs)

        self.active_sources = [s for s in sorted(self.buckets.keys()) if len(self.buckets[s]) > 0]
        if not self.active_sources:
            raise ValueError(f"Пустой датасет Фазы 3 (split={self.split}): {dfs_to_load}")

        self.weights = []
        for s in self.active_sources:
            w = float(self.source_weights.get(s, 0.1))
            if s.startswith("drill_"):
                w *= self.drill_weight_mult
            self.weights.append(max(1e-6, w))

        self.memory_mix_ratio = min(0.5, max(0.0, float(memory_mix_ratio)))
        self.tokenizer = tokenizer
        self.bb_df = None
        self.bb_toks = None
        self.bb_mask = None
        if (
            self.memory_mix_ratio > 0.0
            and self.tokenizer is not None
            and babilong_manifest and os.path.exists(babilong_manifest)
            and babilong_tokens and os.path.exists(babilong_tokens)
            and babilong_mask and os.path.exists(babilong_mask)
        ):
            full_bb = pd.read_parquet(babilong_manifest)
            bb_cut = int(len(full_bb) * (1.0 - self.eval_holdout_frac))
            if self.split == "train":
                self.bb_df = full_bb.iloc[:bb_cut].reset_index(drop=True)
            elif self.split == "eval":
                self.bb_df = full_bb.iloc[bb_cut:].reset_index(drop=True)
            else:
                self.bb_df = full_bb.reset_index(drop=True)
            n_t = os.path.getsize(babilong_tokens) // 2
            self.bb_toks = np.memmap(babilong_tokens, dtype=np.uint16, mode="r", shape=(n_t,))
            self.bb_mask = np.memmap(babilong_mask, dtype=np.uint8, mode="r", shape=(n_t,))

        tot_items = sum(len(v) for v in self.buckets.values())
        print(
            f"[Phase3Dataset | split={self.split}] Источников: {len(self.active_sources)} "
            f"({tot_items:,} задач, holdout={self.eval_holdout_frac*100:.0f}%, "
            f"babilong={len(self.bb_df) if self.bb_df is not None else 0:,}, "
            f"excluded_simple={dropped_banned})",
            flush=True,
        )

    def _format_record(self, rec: Dict[str, Any], src: str) -> Dict[str, Any]:
        msgs = json.loads(rec["prompt"]) if isinstance(rec["prompt"], str) else rec["prompt"]
        user_q = ""
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "user":
                user_q = str(m.get("content", "")).strip()
        ref_text = str(rec.get("reference_text", "")).strip()
        exact = rec.get("exact_target", None)
        if exact is None or pd.isna(exact) or str(exact).strip().lower() in ("", "none", "nan", "null"):
            exact = _infer_exact_target_from_reference(ref_text)
        else:
            exact = str(exact).strip()
        src_name = str(rec.get("source", src))
        ev_mode = str(rec.get("eval_mode", "exact_or_judge"))
        if exact is not None and (src_name.startswith("dm_") or src_name.startswith("drill_") or src_name == "math_grpo"):
            ev_mode = "exact"
        elif exact is not None and ev_mode == "judge_primary":
            ev_mode = "exact_or_judge"
        return {
            "prompt_text": format_chat_prompt(msgs, lang=str(rec.get("lang", "")), enable_tools=self.enable_tools),
            "question_text": user_q,
            "reference_text": ref_text,
            "exact_target": exact,
            "eval_mode": ev_mode,
            "lang": str(rec.get("lang", "en")),
            "source": src_name,
            "sft_solution": ("" if pd.isna(rec.get("sft_solution", None)) else str(rec.get("sft_solution", "")).strip()),
        }

    def sample_stratified_eval(self, n_total: int = 8, seed: int = 2026) -> List[Dict[str, Any]]:
        """Выбирает стратифицированный набор валидации строго из holdout-сплита."""
        rng = random.Random(seed)
        out: List[Dict[str, Any]] = []
        srcs = list(self.active_sources)
        rng.shuffle(srcs)
        for s in srcs:
            if len(out) >= n_total:
                break
            rec = rng.choice(self.buckets[s])
            out.append(self._format_record(rec, s))
        return out

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        rng = random.Random(self.seed)
        shuffled: Dict[str, List[Dict[str, Any]]] = {}
        cursors: Dict[str, int] = {}
        for s in self.active_sources:
            items = list(self.buckets[s])
            rng.shuffle(items)
            shuffled[s] = items
            cursors[s] = 0

        for _ in range(self.start_step):
            src = rng.choices(self.active_sources, weights=self.weights, k=1)[0]
            cursors[src] = (cursors[src] + 1) % len(shuffled[src])

        bb_idxs = list(range(len(self.bb_df))) if self.bb_df is not None else []
        if bb_idxs:
            rng.shuffle(bb_idxs)
        bb_cur = 0

        while True:
            if bb_idxs and rng.random() < self.memory_mix_ratio:
                row = self.bb_df.iloc[bb_idxs[bb_cur]]
                bb_cur = (bb_cur + 1) % len(bb_idxs)
                if bb_cur == 0:
                    rng.shuffle(bb_idxs)
                off = int(row["offset_tokens"])
                ln = int(row["token_length"])
                raw_t = np.asarray(self.bb_toks[off : off + ln], dtype=np.int64)
                raw_m = np.asarray(self.bb_mask[off : off + ln], dtype=np.uint8)
                ans_pos = np.flatnonzero(raw_m > 0)
                if len(ans_pos) > 0 and int(ans_pos[0]) >= 16:
                    split_i = int(ans_pos[0])
                    p_txt = self.tokenizer.decode(raw_t[:split_i].tolist(), skip_special_tokens=False)
                    tgt_txt = self.tokenizer.decode(raw_t[ans_pos].tolist(), skip_special_tokens=True).strip()
                    if tgt_txt:
                        yield {
                            "prompt_text": p_txt,
                            "question_text": p_txt[-400:],
                            "reference_text": tgt_txt,
                            "exact_target": tgt_txt,
                            "eval_mode": "exact_str",
                            "lang": "en",
                            "source": "babilong_0_4k",
                            "max_prompt_len": 4096,
                            "max_new_tokens": 48,
                        }
                        continue

            src = rng.choices(self.active_sources, weights=self.weights, k=1)[0]
            idx = cursors[src]
            cursors[src] = (idx + 1) % len(shuffled[src])
            if cursors[src] == 0:
                rng.shuffle(shuffled[src])
            yield self._format_record(shuffled[src][idx], src)