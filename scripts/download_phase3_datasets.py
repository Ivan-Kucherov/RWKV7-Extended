# scripts\download_phase3_datasets.py
# download_phase3_datasets.py
# =============================================================================
# СКАЧИВАНИЕ И УНИФИКАЦИЯ 6 МАТЕМАТИЧЕСКИХ ДАТАСЕТОВ ДЛЯ ФАЗЫ 3 (GRPO + LLM-JUDGE)
# =============================================================================
import os
os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"

import re
import json
import argparse
from typing import Any, Dict, List, Optional

import pandas as pd
from datasets import load_dataset


SYS_PROMPT_EN = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. "
    "The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. "
    "The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, "
    "i.e., <think> reasoning process here </think><answer> answer here </answer>"
)

SYS_PROMPT_RU = (
    "Диалог между Пользователем и Ассистентом. Пользователь задает вопрос, а Ассистент решает его. "
    "Ассистент сначала записывает ход рассуждений внутри тегов <think> </think>, а затем дает финальный ответ "
    "внутри тегов <answer> </answer>, например: <think> ход рассуждений </think><answer> финальный ответ </answer>"
)


def extract_last_boxed(text: str) -> Optional[str]:
    """Извлекает содержимое последнего \\boxed{...} с учётом вложенных фигурных скобок."""
    if not text:
        return None
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        val = text[start : i - 1].strip()
        return val if val else None
    return None


def last_sentences(text: str, n: int = 2) -> str:
    """Возвращает последние n непустых предложений текста."""
    if not text:
        return ""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if p.strip()]
    return " ".join(parts[-n:]) if parts else text.strip()


def make_messages(question: str, lang: str) -> str:
    sys_p = SYS_PROMPT_RU if lang == "ru" else SYS_PROMPT_EN
    msgs = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": str(question).strip()},
    ]
    return json.dumps(msgs, ensure_ascii=False)


def normalize_prompt_field(raw_prompt: Any, lang: str) -> str:
    """Преобразует поле prompt (list[dict] или str) к JSON-строке единого контракта."""
    if isinstance(raw_prompt, str):
        return make_messages(raw_prompt, lang)
    if isinstance(raw_prompt, list) and len(raw_prompt) > 0:
        user_texts = [str(m.get("content", "")) for m in raw_prompt if isinstance(m, dict) and m.get("role") == "user"]
        if user_texts:
            return make_messages("\n".join(user_texts), lang)
        return json.dumps(raw_prompt, ensure_ascii=False)
    return make_messages(str(raw_prompt), lang)


def process_gsm8k_grpo(max_rows: int = 0) -> List[Dict[str, Any]]:
    print("[1/6] Загрузка AlistairPullen/gsm8k-grpo-format...")
    ds = load_dataset("AlistairPullen/gsm8k-grpo-format", split="train")
    rows = []
    for ex in ds:
        gt = str(ex.get("ground_truth", ex.get("answer", ""))).strip()
        if not gt:
            continue
        p_raw = ex.get("prompt", ex.get("question", ""))
        rows.append({
            "prompt": normalize_prompt_field(p_raw, "en"),
            "reference_text": gt,
            "exact_target": gt,
            "eval_mode": "exact",
            "lang": "en",
            "source": "gsm8k_grpo",
        })
        if max_rows > 0 and len(rows) >= max_rows:
            break
    print(f"  -> {len(rows)} примеров")
    return rows


def process_math_8k(max_rows: int = 0) -> List[Dict[str, Any]]:
    print("[2/6] Загрузка Dongwei/Math_8K_for_GRPO...")
    ds = load_dataset("Dongwei/Math_8K_for_GRPO", split="train")
    rows = []
    for ex in ds:
        prob = str(ex.get("problem", ex.get("question", ""))).strip()
        sol = str(ex.get("solution", ex.get("answer", ""))).strip()
        if not prob or not sol:
            continue
        boxed = extract_last_boxed(sol)
        ref = last_sentences(sol, 2)
        rows.append({
            "prompt": make_messages(prob, "en"),
            "reference_text": ref,
            "exact_target": boxed,
            "eval_mode": "exact_or_judge",
            "lang": "en",
            "source": "math_8k",
        })
        if max_rows > 0 and len(rows) >= max_rows:
            break
    print(f"  -> {len(rows)} примеров")
    return rows


def process_grpo_sft_2_5k(max_rows: int = 0, sft_out_path: str = "") -> List[Dict[str, Any]]:
    print("[3/6] Загрузка fhai50032/GRPO-SFT-2.5k...")
    ds = load_dataset("fhai50032/GRPO-SFT-2.5k", split="train")
    rows = []
    sft_rows = []
    for ex in ds:
        inp = str(ex.get("input", ex.get("prompt", ex.get("question", "")))).strip()
        ans = str(ex.get("correct_answer", ex.get("answer", ""))).strip()
        thinking = str(ex.get("thinking", "")).strip()
        if not inp or not ans:
            continue
        rows.append({
            "prompt": make_messages(inp, "en"),
            "reference_text": ans,
            "exact_target": None,
            "eval_mode": "judge_primary",
            "lang": "en",
            "source": "grpo_sft_2_5k",
        })
        if thinking and len(sft_rows) < 1000:
            sft_rows.append({
                "prompt": make_messages(inp, "en"),
                "thinking": thinking,
                "answer": ans,
            })
        if max_rows > 0 and len(rows) >= max_rows:
            break
    if sft_out_path and sft_rows:
        pd.DataFrame(sft_rows).to_parquet(sft_out_path, index=False)
        print(f"  -> SFT-разогрев сохранён: {sft_out_path} ({len(sft_rows)} строк)")
    print(f"  -> {len(rows)} примеров")
    return rows


def process_math_grpo(max_rows: int = 0) -> List[Dict[str, Any]]:
    print("[4/6] Загрузка m-gopichand/math_grpo...")
    ds = load_dataset("m-gopichand/math_grpo", split="train")
    rows = []
    for ex in ds:
        q = str(ex.get("Questions", ex.get("question", ex.get("problem", "")))).strip()
        ans = str(ex.get("Answers", ex.get("answer", ""))).strip()
        app = str(ex.get("Approach", ex.get("solution", ""))).strip()
        if not q or not ans:
            continue
        ref = ans if not app else f"{ans} ({last_sentences(app, 1)})"
        rows.append({
            "prompt": make_messages(q, "en"),
            "reference_text": ref,
            "exact_target": ans,
            "eval_mode": "exact_or_judge",
            "lang": "en",
            "source": "math_grpo",
        })
        if max_rows > 0 and len(rows) >= max_rows:
            break
    print(f"  -> {len(rows)} примеров")
    return rows


def process_minerva_math_ru(max_rows: int = 0) -> List[Dict[str, Any]]:
    print("[5/6] Загрузка IgnatM/minerva_math_ru...")
    try:
        ds = load_dataset("IgnatM/minerva_math_ru", split="test")
    except Exception:
        ds = load_dataset("IgnatM/minerva_math_ru", split="train")
    rows = []
    for ex in ds:
        q = str(ex.get("question", ex.get("problem", ex.get("text", "")))).strip()
        sol = str(ex.get("solution", ex.get("answer", ""))).strip()
        if not q or not sol:
            continue
        boxed = extract_last_boxed(sol)
        if boxed is None and "answer" in ex and ex["answer"] is not None:
            ans_str = str(ex["answer"]).strip()
            if len(ans_str) <= 40:
                boxed = ans_str
        rows.append({
            "prompt": make_messages(q, "ru"),
            "reference_text": last_sentences(sol, 2),
            "exact_target": boxed,
            "eval_mode": "exact_or_judge",
            "lang": "ru",
            "source": "minerva_math_ru",
        })
        if max_rows > 0 and len(rows) >= max_rows:
            break
    print(f"  -> {len(rows)} примеров")
    return rows


def process_orca_math_ru(max_rows: int = 40000) -> List[Dict[str, Any]]:
    print("[6/7] Загрузка d0rj/orca-math-word-problems-200k-ru...")
    ds = load_dataset("d0rj/orca-math-word-problems-200k-ru", split="train")
    rows = []
    for ex in ds:
        q = str(ex.get("question", "")).strip()
        ans = str(ex.get("answer", "")).strip()
        if not q or not ans:
            continue
        rows.append({
            "prompt": make_messages(q, "ru"),
            "reference_text": ans,
            "exact_target": None,
            "eval_mode": "judge_primary",
            "lang": "ru",
            "source": "orca_math_ru",
        })
        if max_rows > 0 and len(rows) >= max_rows:
            break
    print(f"  -> {len(rows)} примеров")
    return rows


def process_openmath_instruct_2(max_rows: int = 50000) -> List[Dict[str, Any]]:
    print("[7/7] Потоковая загрузка nvidia/OpenMathInstruct-2...")
    ds = load_dataset("nvidia/OpenMathInstruct-2", split="train", streaming=True)
    rows = []
    for ex in ds:
        prob = str(ex.get("problem", "")).strip()
        exp = str(ex.get("expected_answer", "")).strip()
        sol = str(ex.get("generated_solution", "")).strip()
        if not prob or not exp or len(prob) > 1500:
            continue
        ref = exp if not sol else f"{exp} ({last_sentences(sol, 1)})"
        rows.append({
            "prompt": make_messages(prob, "en"),
            "reference_text": ref,
            "exact_target": exp,
            "eval_mode": "exact_or_judge",
            "lang": "en",
            "source": "openmath_instruct_2",
        })
        if max_rows > 0 and len(rows) >= max_rows:
            break
    print(f"  -> {len(rows)} примеров")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Скачивание и унификация 7 датасетов для Фазы 3 (GRPO)")
    parser.add_argument("--out_dir", type=str, default=r"G:\datasets\phase3_grpo")
    parser.add_argument("--max_orca", type=int, default=40000, help="Ограничение на d0rj/orca-math-word-problems-200k-ru")
    parser.add_argument("--max_openmath2", type=int, default=50000, help="Ограничение на nvidia/OpenMathInstruct-2")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sft_path = os.path.join(args.out_dir, "phase3_sft_warmup.parquet")
    out_parquet = os.path.join(args.out_dir, "phase3_unified.parquet")

    all_rows: List[Dict[str, Any]] = []
    loaders = [
        lambda: process_gsm8k_grpo(),
        lambda: process_math_8k(),
        lambda: process_grpo_sft_2_5k(sft_out_path=sft_path),
        lambda: process_math_grpo(),
        lambda: process_minerva_math_ru(),
        lambda: process_orca_math_ru(max_rows=args.max_orca),
        lambda: process_openmath_instruct_2(max_rows=args.max_openmath2),
    ]
    for fn in loaders:
        try:
            all_rows.extend(fn())
        except Exception as e:
            print(f"[Warning] Ошибка загрузки одного из датасетов: {e}")

    df = pd.DataFrame(all_rows)
    df.to_parquet(out_parquet, index=False)
    print(f"\n[Done] Сохранено {len(df)} унифицированных примеров -> {out_parquet}")
    if len(df) > 0:
        print(df["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
