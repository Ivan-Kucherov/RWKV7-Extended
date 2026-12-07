# src\phase3_verifier.py
# phase3_verifier.py
# =============================================================================
# ГИБРИДНЫЙ ВЕРИФИКАТОР ФАЗЫ 3: REGEX / SYMPY + LLM-AS-A-JUDGE (K2-HORIZON 0.9B)
# =============================================================================
import os
import re
import json
import time
import random
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

import torch

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        parse_expr,
        standard_transformations,
        implicit_multiplication_application,
    )
    HAS_SYMPY = True
    _SYMPY_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
except Exception:
    HAS_SYMPY = False
    _SYMPY_TRANSFORMS = ()


JUDGE_PROMPT_TEMPLATE = (
    "You are a strict math grading assistant. Compare the Student Answer with the Reference Answer for the given Question.\n"
    "Ignore differences in wording, language (Russian/English), or formatting (e.g., \"4 people\" vs \"4\", \"0.5\" vs \"1/2\").\n"
    "If the Student Answer gives the exact same final result as the Reference Answer, output ONLY: VERDICT: YES\n"
    "Otherwise, output ONLY: VERDICT: NO\n\n"
    "Question: {question_text}\n"
    "Reference Answer: {reference_text}\n"
    "Student Answer: {pred_answer}\n"
    "VERDICT:"
)

ERNIE_REASONING_AUDIT_PROMPT = (
    "You are an expert math and reasoning evaluator.\n"
    "1. Compare the Student Answer with the Reference Answer for the Question.\n"
    "2. Evaluate the quality and coherence of the Student Reasoning Tail (last ~512 tokens): check for logic breakdown, nonsense, repetition, or guessing.\n"
    "Output ONLY one line:\n"
    "- VERDICT: YES (if the final answer matches the reference AND the reasoning is coherent)\n"
    "- VERDICT: PARTIAL (if the final answer matches, but the reasoning tail has gibberish/flaws)\n"
    "- VERDICT: NO (if the final answer is wrong or the reasoning is completely broken)\n\n"
    "Question: {question_text}\n"
    "Reference Answer: {reference_text}\n"
    "Student Reasoning Tail:\n{reasoning_tail}\n\n"
    "Student Answer: {pred_answer}\n"
    "VERDICT:"
)


STEP_ERROR_LOC_PROMPT = (
    "You are a strict mathematical process-supervision judge.\n"
    "You are given a Problem, a Reference Solution, and a Student Solution split into numbered steps [S1]..[SN].\n"
    "Find the 1-based index of the FIRST step where the student makes a mathematical, logical, coding, or tool-reading error.\n"
    "Rules:\n"
    "- Ignore valid alternative solution methods that differ from the reference but are mathematically sound.\n"
    "- If a step has a wrong formula, arithmetic/sign mistake, buggy code, misreads <tool_response>, or hallucinates a wrong result, report that step index.\n"
    "- If ALL steps and the final answer are mathematically valid, return 0.\n"
    "Output ONLY a single JSON object with no extra text: {{\"first_error_step\": <int>, \"reason\": \"<short reason>\"}}\n\n"
    "Problem:\n{question_text}\n\n"
    "Reference Solution:\n{reference_solution}\n\n"
    "Student Solution Steps (1..{n_steps}):\n{numbered_steps}\n\n"
    "JSON:"
)


def split_reasoning_into_steps(text: str, max_steps: int = 12) -> List[str]:
    """Разбивает рассуждение на логические шаги (не разрывая блоки <tool_call> и <tool_response>)."""
    s = (text or "").replace("\r\n", "\n").strip()
    if not s:
        return []
    # Защищаем переводы строк внутри XML-блоков тулов
    protected: List[str] = []

    def _mask_xml(m: re.Match) -> str:
        protected.append(m.group(0))
        return f"__XML_BLK_{len(protected) - 1}__"

    s_masked = re.sub(
        r"<tool_(?:call|response)[^>]*>.*?</tool_(?:call|response)>",
        _mask_xml,
        s,
        flags=re.DOTALL,
    )
    raw_parts = [p.strip() for p in re.split(r"\n\s*\n+", s_masked) if p.strip()]
    if len(raw_parts) <= 1:
        raw_parts = [p.strip() for p in s_masked.splitlines() if p.strip()]

    steps: List[str] = []
    for p in raw_parts:
        for idx, blk in enumerate(protected):
            p = p.replace(f"__XML_BLK_{idx}__", blk)
        steps.append(p)

    # Сливаем лишние короткие хвостовые шаги, если шагов больше max_steps
    while len(steps) > max_steps:
        steps[-2] = steps[-2] + "\n" + steps[-1]
        steps.pop()
    return steps


def format_numbered_steps(steps: List[str]) -> str:
    return "\n\n".join(f"[S{i + 1}] {st}" for i, st in enumerate(steps))


def parse_step_error_json(txt: str, n_steps: int) -> Optional[int]:
    """Извлекает 1-based индекс первого ошибочного шага (0 = ошибок нет) из ответа судьи."""
    raw = (txt or "").strip()
    if not raw:
        return None
    # 1. Пробуем распарсить JSON-объект (в том числе внутри ```json ... ```)
    for m in re.finditer(r"\{[^{}]*\"first_error_step\"[^{}]*\}", raw, flags=re.DOTALL):
        try:
            obj = json.loads(m.group(0))
            val = int(obj["first_error_step"])
            if 0 <= val <= n_steps:
                return val
        except Exception:
            pass
    # 2. Резервный regex по ключу или тегу
    m2 = re.findall(r"(?:first_error_step|FIRST_ERROR_STEP)\s*[\"']?\s*[:=]\s*(\d+)", raw)
    if m2:
        val = int(m2[-1])
        if 0 <= val <= n_steps:
            return val
    return None


def detect_degeneration_and_loop(text: str, prompt_text: str = "") -> Tuple[bool, str]:
    """
    Детектор зацикливания, CJK-глитчей, ролевой спутанности и символьного бреда.
    """
    if not text:
        return False, ""

    # 0a. CJK / редкие символы-глитчи, отсутствующие в промпте
    cjk_pat = r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u2700-\u27bf]"
    prompt_cjk = set(re.findall(cjk_pat, prompt_text or ""))
    new_cjk = [ch for ch in re.findall(cjk_pat, text) if ch not in prompt_cjk]
    if len(new_cjk) >= 2:
        return True, "cjk_glitch"

    # 0b. Ролевая спутанность внутри <think> (генерация диалога с User:/Assistant:)
    _tp0 = text.split("</think>", 1)[0] if "</think>" in text else text
    if re.search(r"(?:^|\n)\s*(?:User|Assistant|Вопрошен)\s*:|</user>", _tp0, flags=re.IGNORECASE):
        return True, "role_confusion"

    # 1a. Точный (без схлопывания цифр) детектор повторов 8-грамм по всему тексту
    raw_toks = re.findall(r"[a-zA-Zа-яА-Я0-9_+\-*/^.=()]+", text)
    if len(raw_toks) >= 80:
        ng8_raw = [tuple(raw_toks[j : j + 8]) for j in range(len(raw_toks) - 7)]
        if len(set(ng8_raw)) / max(1, len(ng8_raw)) < 0.30:
            return True, "raw_loop"

    # 1b. Счётные циклы (460e^27, 470e^28...) ловим только в хвосте по 8-граммам + частоте
    think_part = text.split("</think>", 1)[0] if "</think>" in text else text
    norm_tail = re.sub(r"\d+", "#", think_part[-1200:])
    ntoks = re.findall(r"[a-zA-Zа-яА-Я_#+\-*/^.=()]+", norm_tail)
    if len(ntoks) >= 70:
        ng8_n = [tuple(ntoks[j : j + 8]) for j in range(len(ntoks) - 7)]
        if len(set(ng8_n)) / max(1, len(ng8_n)) < 0.25:
            counts = {}
            for g in ng8_n:
                counts[g] = counts.get(g, 0) + 1
            if max(counts.values()) >= 6:
                return True, "norm_tail_loop"

    # 2. Детектор бреда в конце рассуждений (не триггерится на чистых вычислениях с дробями)
    tail = think_part[-400:]
    words = re.findall(r"[a-zA-Zа-яА-Я]{3,}", tail)
    gib_high_exp = re.findall(r"(?:\d+[a-zA-Z]\^\d{2,}|[a-zA-Z]\^\d{2,})", tail)
    if len(gib_high_exp) >= 10:
        return True, "gibberish_tail"
    gib_tokens = re.findall(r"(?:\d+[a-zA-Z]\^\d+|[a-zA-Z]\^\d+)", tail)
    if (len(gib_tokens) >= 16 and len(words) < 6) or len(gib_tokens) >= 30:
        return True, "gibberish_tail"
    has_math_ops = bool(re.search(r"[=+\-*/]", tail) and re.search(r"\d", tail))
    if len(tail) >= 240 and len(words) < 3 and not has_math_ops:
        return True, "no_words_tail"

    return False, ""


def extract_answer_and_format_reward(completion_text: str, prompt_text: str = "") -> Tuple[str, float, float, float]:
    """
    Разбирает ответ кандидата в современном reasoning-формате:
      <think>\n...\n</think>\nФинальный ответ (предпочтительно с \\boxed{...})
    Возвращает:
      (pred_answer, format_reward, think_ok, answer_ok)
    Штрафы:
      - -0.5 при зацикливании или бреде в конце think
      - -0.4 при повторе </think> или лишнем <think>
      - -0.2 если модель не закрыла </think>
    """
    text = completion_text or ""
    think_ok = 0.0
    answer_ok = 0.0

    # Проверка повторов </think> и <think>
    if text.count("</think>") > 1 or text.count("<think>") > 0:
        return "", -0.4, 0.0, 0.0

    # Проверка циклов, CJK-глитчей и бреда
    is_loop, _ = detect_degeneration_and_loop(text, prompt_text=prompt_text)
    if is_loop:
        return "", -0.5, 0.0, 0.0

    if "</think>" in text:
        think_body, after_think = text.split("</think>", 1)
        think_body = think_body.strip()
        after_think = after_think.strip()
        if len(think_body) >= 40:
            think_ok = 0.1
    else:
        # Без </think> ответ извлекается ТОЛЬКО при наличии явного \boxed{...}
        # (исключает ложные acc=1.0 от случайного числа в обрыве 1024-токенового мусора)
        boxed_fb = _extract_boxed(text)
        pred_fb = boxed_fb[-1].strip() if boxed_fb else ""
        return pred_fb, -0.2, 0.0, 0.0

    pred_answer = ""
    boxed_think = _extract_boxed(think_body)
    boxed = _extract_boxed(after_think)
    # Обрезанный незакрытый \boxed{ в финальной части -> штраф -0.4
    if after_think.count("\\boxed{") > len(boxed):
        return "", -0.4, 0.0, 0.0
    if len(boxed_think) > 4 or len(boxed) > 3:
        return (boxed[-1].strip() if boxed else ""), -0.3, 0.0, 0.0
    if boxed:
        uniq_b = []
        for b_v in boxed:
            b_s = b_v.strip()
            if b_s and b_s not in uniq_b:
                uniq_b.append(b_s)
        pred_answer = ", ".join(uniq_b) if len(uniq_b) > 1 else (uniq_b[-1] if uniq_b else "")
    else:
        ans_matches = re.findall(r"<answer>(.*?)</answer>", after_think, flags=re.DOTALL | re.IGNORECASE)
        if ans_matches:
            pred_answer = ans_matches[-1].strip()
        elif after_think:
            lines = [ln.strip() for ln in after_think.splitlines() if ln.strip()]
            pred_answer = lines[-1] if lines else ""
            pred_answer = re.sub(r"^(?:Answer|Ответ|Итого|Result)\s*:\s*", "", pred_answer, flags=re.IGNORECASE).strip()

    # Пустой \boxed{} или пустой финальный ответ никогда не получает положительный fmt_reward
    if not pred_answer:
        return "", -0.2, 0.0, 0.0

    if 1 <= len(after_think) <= 450 and "User:" not in after_think:
        answer_ok = 0.1

    fmt_reward = think_ok + answer_ok
    return pred_answer, fmt_reward, think_ok, answer_ok


def _extract_boxed(text: str) -> List[str]:
    """Извлекает содержимое \\boxed{...} с поддержкой произвольной вложенности фигурных скобок."""
    results: List[str] = []
    idx = 0
    marker = "\\boxed{"
    while True:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        start = pos + len(marker)
        depth = 1
        j = start
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            results.append(text[start : j - 1])
            idx = j
        else:
            idx = start
    return results


def _normalize_math_str(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"^(?:Answer|Ответ|Итого|Result)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    boxed = _extract_boxed(s)
    if boxed and s.startswith("\\boxed{"):
        s = boxed[-1].strip()
    s = s.replace("\\$", "").replace("$", "").replace("€", "").replace("£", "").replace("₽", "").replace("¥", "")
    s = s.replace("\\(", "").replace("\\)", "").replace("−", "-")
    s = re.sub(r"\\(?:quad|qquad|[,!;: ])", " ", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\infty\b|∞|\binfinity\b", "oo", s, flags=re.IGNORECASE)
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ\b|\\degrees?\b|°", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\\(?:text|mathrm|operatorname)\{([^}]*)\}", r"\1", s)
    # Убираем пробелы ДО парсинга \frac (чинит '-\frac{1} { 4027}')
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    for _ in range(4):
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    for _ in range(4):
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\frac(\d)(\d)", r"(\1)/(\2)", s)
    s = s.replace("\\pi", "pi")
    s = s.replace("^", "**")
    if s.startswith("+") and len(s) > 1 and s[1] != "-":
        s = s[1:]
    if s.endswith(".") and len(s) > 1 and s[-2].isdigit():
        s = s[:-1]
    # Разделяем цифру и переменную (3j -> 3*j), не трогая научную нотацию 1e-5 / 1e+5
    s = re.sub(r"(?<=\d)([a-zA-Z])(?![+-]\d)", r"*\1", s)
    return s


def _try_parse_number(s: str) -> Optional[float]:
    s_clean = _normalize_math_str(s)
    if not s_clean:
        return None
    # Вытаскиваем число или дробь, если вокруг остались единицы измерения
    m = re.fullmatch(r"[\(\[]*([+-]?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)[\)\]]*", s_clean)
    if not m:
        return None
    val_str = m.group(1)
    try:
        if "/" in val_str:
            return float(Fraction(val_str))
        return float(val_str)
    except Exception:
        return None


_BOOL_TRUE = {"true", "yes", "да", "верно", "истина", "правильно"}
_BOOL_FALSE = {"false", "no", "нет", "неверно", "ложь", "неправильно"}


def _normalize_bool(s: str) -> Optional[bool]:
    clean = re.sub(r"^[\s\(\[\{\$\\text]+|[\s\)\]\}\$\.,!:;]+$", "", str(s).strip()).lower()
    clean = re.sub(r"^\\text\{([^}]*)\}$", r"\1", clean).strip().lower()
    if clean in _BOOL_TRUE:
        return True
    if clean in _BOOL_FALSE:
        return False
    return None


def _extract_mc_options(question_text: str) -> Dict[str, str]:
    """Извлекает словарь вариантов ответа {'A': '1/21', 'B': '1/14', ...} из текста задачи."""
    if not question_text:
        return {}
    opts: Dict[str, str] = {}
    pat = re.compile(r"(?:^|\n|\s)(?:\(([A-H])\)|([A-H])[\)\.])\s*([^\n]+)")
    for m in pat.finditer(question_text):
        letter = (m.group(1) or m.group(2)).upper()
        val = m.group(3).strip()
        val = re.split(r"\s{2,}(?=\([A-H]\)|[A-H][\)\.])", val)[0].strip()
        if val and letter not in opts:
            opts[letter] = val
    return opts if len(opts) >= 2 else {}


def _extract_option_letter(s: str) -> Optional[str]:
    """Извлекает букву варианта ответа (A..H), если ответ задан как буква или '(B)'."""
    raw = str(s).strip()
    raw = re.sub(r"^(?:Option|Choice|Answer|Ответ|Вариант)\s*[:\-]?\s*", "", raw, flags=re.IGNORECASE).strip()
    raw = re.sub(r"^\\text\{([^}]*)\}$", r"\1", raw).strip()
    m = re.fullmatch(r"[\(\[\$]*([A-Ha-h])[\)\]\$\.]*", raw)
    if m:
        return m.group(1).upper()
    return None


def _check_single_deterministic(pred_answer: str, exact_target: str, mc_options: Optional[Dict[str, str]] = None) -> Optional[bool]:
    if not exact_target or not pred_answer:
        return None

    # 1. Булева эквивалентность: true == yes == да, false == no == нет
    bp = _normalize_bool(pred_answer)
    bg = _normalize_bool(exact_target)
    if bp is not None and bg is not None:
        return bp == bg

    # 2. Варианты ответа (A..H): буква <-> буква и буква <-> значение варианта из вопроса
    lp = _extract_option_letter(pred_answer)
    lg = _extract_option_letter(exact_target)
    if lp is not None and lg is not None:
        return lp == lg
    if mc_options:
        # Ответ вида '(B) 1/14' -> пробуем вытащить ведущую букву
        if lp is None:
            m_pref = re.match(r"^(?:Option\s+)?[\(\[]([A-Ha-h])[\)\]]\s*(.+)$", str(pred_answer).strip(), flags=re.IGNORECASE)
            if m_pref:
                lp = m_pref.group(1).upper()
        if lp is not None and lp in mc_options:
            if lg is not None:
                return lp == lg
            sub = _check_single_deterministic(mc_options[lp], exact_target, mc_options=None)
            if sub is not None:
                return sub
        if lg is not None and lg in mc_options and lp is None:
            sub = _check_single_deterministic(pred_answer, mc_options[lg], mc_options=None)
            if sub is not None:
                return sub

    return _check_math_core(pred_answer, exact_target)


def check_deterministic(pred_answer: str, exact_target: Optional[str], question_text: str = "") -> Optional[bool]:
    """
    Быстрая детерминированная проверка с поддержкой true=yes/false=no,
    вариантов ответа (A..H) и многокомпонентных ответов (через запятую).
    """
    if not exact_target or not pred_answer:
        return None
    mc_opts = _extract_mc_options(question_text)
    direct = _check_single_deterministic(pred_answer, exact_target, mc_options=mc_opts)
    if direct is not None:
        return direct

    # Многокомпонентные ответы (напр. '0.4, 23' vs '2/5, 23')
    if ("," in exact_target or ";" in exact_target) and ("," in pred_answer or ";" in pred_answer):
        p_parts = [x.strip() for x in re.split(r"[,;]", pred_answer) if x.strip()]
        g_parts = [x.strip() for x in re.split(r"[,;]", exact_target) if x.strip()]
        if len(p_parts) == len(g_parts) and 2 <= len(g_parts) <= 4:
            res_parts = [_check_single_deterministic(pp, gp, mc_options=mc_opts) for pp, gp in zip(p_parts, g_parts)]
            if all(r is True for r in res_parts):
                return True
            if any(r is False for r in res_parts):
                return False
    return None


def _check_math_core(pred_answer: str, exact_target: str) -> Optional[bool]:
    """
    Быстрая детерминированная проверка:
      - True: точное совпадение (строковое, числовое |diff| < 1e-4, или символьное через SymPy)
      - False: оба распарсились как числа, но числа разные
      - None: неоднозначно (нужен LLM-Judge)
    """
    if not exact_target or not pred_answer:
        return None
    if str(exact_target).strip().lower() in ("none", "nan", "null"):
        return None

    # Если в эталоне нет '=', а модель написала 'x = -3' или 'c=10' -> берём правую часть
    p_cand = pred_answer.rsplit("=", 1)[-1].strip() if ("=" not in exact_target and "=" in pred_answer) else pred_answer
    if not p_cand:
        p_cand = pred_answer

    norm_p = _normalize_math_str(p_cand)
    norm_g = _normalize_math_str(exact_target)
    if not norm_p or not norm_g:
        return None
    if norm_p.lower() == norm_g.lower():
        return True

    num_p = _try_parse_number(p_cand)
    num_g = _try_parse_number(exact_target)
    if num_p is not None and num_g is not None:
        return abs(num_p - num_g) < 1e-4

    # Если эталон — чистое число, а в ответе остались единицы (напр. 375\ \text{nanograms}, 640 долларов)
    if num_g is not None and num_p is None:
        raw_p = re.sub(r"\\(?:quad|qquad|[,!;: ])", " ", str(p_cand))
        raw_p = re.sub(r"\\(?:text|mathrm|operatorname)\{([^}]*)\}", r"\1", raw_p)
        raw_p = raw_p.replace("\\$", "").replace("$", "").replace("−", "-").strip()
        raw_p = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", raw_p)
        m_unit = re.fullmatch(
            r"[\(\[$€£]*([+-]?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)[\)\]]*\s*([a-zA-Zа-яА-ЯёЁ°%][a-zA-Zа-яА-ЯёЁ°%\s\./\-]*)",
            raw_p,
        )
        if m_unit:
            tail_unit = m_unit.group(2).strip().lower()
            if tail_unit not in {"pi", "e", "i", "x", "y", "z", "n", "k", "t", "a", "b", "c"}:
                try:
                    val_str = m_unit.group(1)
                    num_p_unit = float(Fraction(val_str)) if "/" in val_str else float(val_str)
                    return abs(num_p_unit - num_g) < 1e-4
                except Exception:
                    pass

    if HAS_SYMPY and len(norm_p) <= 100 and len(norm_g) <= 100:
        try:
            sym_locals = {
                ch: sp.Symbol(ch)
                for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            }
            sym_locals["pi"] = sp.pi
            sym_locals["sqrt"] = sp.sqrt
            sym_locals["oo"] = sp.oo
            sym_locals["inf"] = sp.oo
            expr_p = parse_expr(norm_p, local_dict=sym_locals, transformations=_SYMPY_TRANSFORMS)
            expr_g = parse_expr(norm_g, local_dict=sym_locals, transformations=_SYMPY_TRANSFORMS)
            diff = sp.simplify(expr_p - expr_g)
            if diff == 0:
                return True
            if diff.is_number or getattr(diff, "free_symbols", None):
                return False
        except Exception:
            pass

    return None


_EXACT_STR_NEG_RE = re.compile(r"\b(?:not|no|never|neither|instead|rather)\b|n't\b", flags=re.IGNORECASE)
_EXACT_STR_WRAP_RE = re.compile(
    r"^(?:(?:answer|ответ|location|the answer is|final answer)\s*[:\-]?\s*)*"
    r"(?:(?:[a-z]+\s+)?(?:is|was|are|were|went|moved|travelled|traveled)\s+)?"
    r"(?:(?:in|at|to|into|on|from)\s+)?(?:(?:the|a|an)\s+)?",
    flags=re.IGNORECASE,
)


def _clean_exact_entity(s: str) -> str:
    s = str(s).strip().strip("\"'`.,!?;:()[]")
    s = _EXACT_STR_WRAP_RE.sub("", s).strip().strip("\"'`.,!?;:()[]")
    return re.sub(r"\s+", " ", s).lower()


def _grade_exact_str(first_line: str, exact_target: str) -> bool:
    tgt_raw = str(exact_target or "").strip()
    if not tgt_raw or not first_line:
        return False
    boxed = _extract_boxed(first_line)
    cand = boxed[-1].strip() if boxed else first_line.strip()
    if _EXACT_STR_NEG_RE.search(cand) and not _EXACT_STR_NEG_RE.search(tgt_raw):
        return False
    if "," in tgt_raw:
        t_items = [_clean_exact_entity(x) for x in re.split(r"[,;]|\band\b", tgt_raw, flags=re.IGNORECASE) if x.strip()]
        p_items = [_clean_exact_entity(x) for x in re.split(r"[,;/]|\b(?:and|or)\b", cand, flags=re.IGNORECASE) if x.strip()]
        return len(p_items) == len(t_items) and set(p_items) == set(t_items)
    if re.search(r"[,;/]|\b(?:and|or)\b", cand, flags=re.IGNORECASE):
        return False
    return _clean_exact_entity(cand) == _clean_exact_entity(tgt_raw)


def _load_dotenv_if_needed(env_path: str = ".env"):
    """Подгружает ключи из .env в os.environ, если они ещё не заданы в окружении."""
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    except Exception:
        pass


class K2JudgeVerifier:
    """
    Гибридный оценщик для Фазы 3:
      1) Награда за формат (<think>...</think> и <answer>...</answer>)
      2) Быстрая детерминированная проверка (Regex / Fraction / SymPy)
      3) LLM-as-a-Judge через уже загруженную в BF16 K2-Horizon (0.9B) с оценкой уверенности
      4) Внешний арбитраж: OpenRouter (:free) -> Google Gemma 4 -> платный резерв OpenRouter
         (платный резерв только при низкой уверенности K2 и неанглийском тексте)
    """
    def __init__(
        self,
        k2_model: Any,
        k2_tokenizer: Any,
        device: str = "cuda",
        gemma_api_key: Optional[str] = None,
        gemma_model: str = "models/gemma-4-31b-it",
        openrouter_api_key: Optional[str] = None,
        openrouter_models: Optional[List[str]] = None,
        paid_fallback_models: Optional[List[str]] = None,
        gemma_audit_rate: float = 0.0,
        k2_low_conf_thresh: float = 0.70,
        k2_prob: float = 0.0,
        api_explore_prob: float = 0.25,
        api_timeout: float = 10.0,
        ernie_reasoning_audit_rate: float = 0.0,
        ernie_model: str = "baidu/ernie-5.5-flash-preview:free",
    ):
        _load_dotenv_if_needed()
        self.k2_model = k2_model
        self.k2_tokenizer = k2_tokenizer
        self.device = device
        self.gemma_api_key = ""
        self.gemma_model = gemma_model if gemma_model.startswith("models/") else f"models/{gemma_model}"
        self.openrouter_api_key = openrouter_api_key or os.environ.get("OPENROUTER_API_KEY") or ""
        self.openrouter_models = list(
            openrouter_models
            or [
                "upstage/solar-mini-4-5",
            ]
        )
        # Быстрый платный резерв (p50=1.04s, F1=100%), вызывается только если все :free модели недоступны
        self.paid_fallback_models = list(
            paid_fallback_models
            or [
                "upstage/solar-mini-4-5",
            ]
        )
        self.gemma_audit_rate = max(0.0, float(gemma_audit_rate))
        self.k2_low_conf_thresh = float(k2_low_conf_thresh)
        self.k2_prob = min(1.0, max(0.0, float(k2_prob)))
        self.api_explore_prob = min(1.0, max(0.0, float(api_explore_prob)))
        self.api_timeout = max(2.0, float(api_timeout))
        self.ernie_reasoning_audit_rate = min(1.0, max(0.0, float(ernie_reasoning_audit_rate)))
        self.ernie_model = ernie_model

        # Пул бесплатных API-судей и статистика задержки (EMA) для динамического выбора самой быстрой модели
        self._free_api_pool: List[Tuple[str, str]] = []
        if self.openrouter_api_key:
            for mdl in self.openrouter_models:
                self._free_api_pool.append(("openrouter", mdl))
        if self.gemma_api_key:
            self._free_api_pool.append(("gemma", self.gemma_model))
            if self.gemma_model != "models/gemma-4-26b-a4b-it":
                self._free_api_pool.append(("gemma", "models/gemma-4-26b-a4b-it"))

        self._stats_lock = threading.Lock()
        self._api_err_logged: int = 0
        self._api_stats: Dict[Tuple[str, str], Dict[str, float]] = {
            k: {"ema_sec": 4.0, "samples": 0.0, "fail_streak": 0.0, "cooldown_until": 0.0}
            for k in self._free_api_pool
        }

        if self.k2_tokenizer is not None and self.k2_tokenizer.pad_token_id is None:
            self.k2_tokenizer.pad_token_id = self.k2_tokenizer.eos_token_id or 0

    @staticmethod
    def _is_non_english(text: str) -> bool:
        """Возвращает True, если текст содержит заметное число нелатинских букв (не английский язык)."""
        if not text:
            return False
        non_ascii_alpha = sum(1 for ch in text if ch.isalpha() and ord(ch) > 127)
        return non_ascii_alpha >= 2

    @staticmethod
    def _parse_yes_no(txt: str) -> Optional[float]:
        u = (txt or "").upper()
        if not u.strip():
            return None
        if "PARTIAL" in u:
            return 0.5
        m = re.findall(r"VERDICT\s*:\s*(YES|NO)\b", u)
        if m:
            return 1.0 if m[-1] == "YES" else 0.0
        has_yes = bool(re.search(r"\bYES\b", u))
        has_no = bool(re.search(r"\bNO\b", u))
        if has_yes and not has_no:
            return 1.0
        if has_no and not has_yes:
            return 0.0
        if has_yes and has_no:
            return 1.0 if u.rfind("YES") > u.rfind("NO") else 0.0
        return None

    def _call_single_openrouter(
        self,
        model_name: str,
        prompt: str,
        timeout: Optional[float] = None,
    ) -> Optional[float]:
        if not self.openrouter_api_key:
            return None
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        payload = json.dumps({
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 256,
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            req_timeout = self.api_timeout if timeout is None else float(timeout)
            with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices", [])
            if not choices:
                return None
            msg = choices[0].get("message", {}) or {}
            txt = msg.get("content", "") or ""
            verdict = self._parse_yes_no(txt)
            if verdict is None and msg.get("reasoning"):
                verdict = self._parse_yes_no(msg["reasoning"][-300:])
            return verdict
        except Exception as api_e:
            if getattr(self, "_api_err_logged", 0) < 5:
                self._api_err_logged = getattr(self, "_api_err_logged", 0) + 1
                print(f"  [Warn JudgeAPI] OpenRouter {model_name}: {type(api_e).__name__}: {api_e}", flush=True)
            return None

    def _call_single_gemma(
        self,
        model_name: str,
        prompt: str,
        timeout: Optional[float] = None,
    ) -> Optional[float]:
        if not self.gemma_api_key:
            return None
        mdl = model_name if model_name.startswith("models/") else f"models/{model_name}"
        url = f"https://generativelanguage.googleapis.com/v1beta/{mdl}:generateContent?key={self.gemma_api_key}"
        payload = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 512},
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            req_timeout = self.api_timeout if timeout is None else float(timeout)
            with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cands = data.get("candidates", [])
            if not cands:
                return None
            parts = cands[0].get("content", {}).get("parts", [])
            ans_parts = [p.get("text", "") for p in parts if not p.get("thought", False)]
            txt = "".join(ans_parts) or "".join(p.get("text", "") for p in parts)
            return self._parse_yes_no(txt)
        except Exception:
            return None

    def _get_adaptive_timeout(self, key: Tuple[str, str]) -> float:
        """Разумный таймаут для модели: текущая задержка EMA + 30% (в пределах [3.0, api_timeout * 1.5])."""
        with self._stats_lock:
            st = self._api_stats.get(key)
            if not st or st.get("samples", 0.0) < 1.0:
                return self.api_timeout
            return max(2.5, min(self.api_timeout * 1.4, st["ema_sec"] * 1.30))

    def _record_api_outcome(self, key: Tuple[str, str], ok: bool, elapsed: float):
        now = time.monotonic()
        with self._stats_lock:
            st = self._api_stats.setdefault(
                key, {"ema_sec": 4.0, "samples": 0.0, "fail_streak": 0.0, "cooldown_until": 0.0}
            )
            if ok:
                if st.get("samples", 0.0) < 1.0:
                    st["ema_sec"] = elapsed
                else:
                    st["ema_sec"] = 0.7 * st["ema_sec"] + 0.3 * elapsed
                st["samples"] = st.get("samples", 0.0) + 1.0
                st["fail_streak"] = 0.0
                st["cooldown_until"] = 0.0
            else:
                st["fail_streak"] += 1.0
                st["ema_sec"] = min(60.0, st["ema_sec"] * 1.4 + 2.0)
                if st["fail_streak"] >= 2.0:
                    st["cooldown_until"] = now + min(90.0, 10.0 * st["fail_streak"])

    def _select_free_judge_order(self) -> List[Tuple[str, str]]:
        """
        Динамически ранжирует бесплатные API-судьи по скорости (EMA задержки).
        С вероятностью api_explore_prob ставит первой альтернативную модель для разведки скорости.
        """
        if not self._free_api_pool:
            return []
        now = time.monotonic()
        with self._stats_lock:
            ranked = sorted(
                self._free_api_pool,
                key=lambda k: (1 if now < self._api_stats[k]["cooldown_until"] else 0, self._api_stats[k]["ema_sec"]),
            )
        if len(ranked) > 1 and random.random() < self.api_explore_prob:
            alt_idx = random.randrange(1, len(ranked))
            alt = ranked.pop(alt_idx)
            ranked.insert(0, alt)
        return ranked

    def _judge_openrouter_api(
        self,
        question_text: str,
        reference_text: str,
        pred_answer: str,
        models: Optional[List[str]] = None,
    ) -> Optional[float]:
        """Запрос к OpenRouter для заданного списка моделей."""
        if not self.openrouter_api_key:
            return None
        target_models = self.openrouter_models if models is None else models
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            question_text=question_text[:600],
            reference_text=reference_text[:400],
            pred_answer=pred_answer[:160],
        )
        for mdl in target_models:
            verdict = self._call_single_openrouter(mdl, prompt)
            if verdict is not None:
                return verdict
        return None

    def _judge_gemma_api(self, question_text: str, reference_text: str, pred_answer: str) -> Optional[float]:
        """Запрос к Google Gemma 4 по REST API."""
        if not self.gemma_api_key:
            return None
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            question_text=question_text[:600],
            reference_text=reference_text[:400],
            pred_answer=pred_answer[:160],
        )
        models_to_try = [self.gemma_model]
        if self.gemma_model != "models/gemma-4-26b-a4b-it":
            models_to_try.append("models/gemma-4-26b-a4b-it")
        for mdl in models_to_try:
            verdict = self._call_single_gemma(mdl, prompt)
            if verdict is not None:
                return verdict
        return None

    def _judge_external_api(
        self,
        question_text: str,
        reference_text: str,
        pred_answer: str,
        allow_paid_fallback: bool = False,
    ) -> Optional[float]:
        """
        Динамический каскад внешнего арбитража:
          1) Бесплатные модели (OpenRouter :free + Google Gemma 4) в порядке наименьшей задержки EMA
             с шансом разведки других моделей (api_explore_prob).
          2) Платный резерв OpenRouter (solar-mini-4-5, qwen3.7-flash) — только при allow_paid_fallback=True.
        """
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            question_text=question_text[:600],
            reference_text=reference_text[:400],
            pred_answer=pred_answer[:160],
        )
        for key in self._select_free_judge_order():
            provider, mdl = key
            req_timeout = self._get_adaptive_timeout(key)
            t0 = time.perf_counter()
            if provider == "openrouter":
                v = self._call_single_openrouter(mdl, prompt, timeout=req_timeout)
            else:
                v = self._call_single_gemma(mdl, prompt, timeout=req_timeout)
            dt = time.perf_counter() - t0
            self._record_api_outcome(key, ok=(v is not None), elapsed=dt)
            if v is not None:
                return v

        if allow_paid_fallback:
            return self._judge_openrouter_api(question_text, reference_text, pred_answer, models=self.paid_fallback_models)
        return None

    def _audit_reasoning_ernie(
        self,
        question_text: str,
        reference_text: str,
        reasoning_tail: str,
        pred_answer: str,
    ) -> Optional[float]:
        """Отправляет хвост рассуждений (~512 токенов) и ответ в baidu/ernie-5.5-flash-preview:free для аудита качества."""
        if not self.openrouter_api_key or not reasoning_tail:
            return None
        key = ("openrouter", self.ernie_model)
        prompt = ERNIE_REASONING_AUDIT_PROMPT.format(
            question_text=question_text[:600],
            reference_text=reference_text[:400],
            reasoning_tail=reasoning_tail[-2100:],
            pred_answer=pred_answer[:200],
        )
        t0 = time.perf_counter()
        v = self._call_single_openrouter(self.ernie_model, prompt, timeout=self._get_adaptive_timeout(key))
        self._record_api_outcome(key, ok=(v is not None), elapsed=time.perf_counter() - t0)
        return v

    @torch.no_grad()
    def _judge_batch_k2(self, items: List[Dict[str, str]]) -> Tuple[List[float], List[bool], List[float]]:
        """Батчевый прогон K2-Horizon (greedy, max_new_tokens=12) с расчётом уверенности по логитам."""
        if not items:
            return [], [], []
        if self.k2_model is None or self.k2_tokenizer is None:
            return [0.0] * len(items), [True] * len(items), [0.0] * len(items)

        prompts = [
            JUDGE_PROMPT_TEMPLATE.format(
                question_text=it["question_text"][:400],
                reference_text=it["reference_text"][:300],
                pred_answer=it["pred_answer"][:120],
            )
            for it in items
        ]

        orig_side = getattr(self.k2_tokenizer, "padding_side", "right")
        self.k2_tokenizer.padding_side = "left"
        enc = self.k2_tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        self.k2_tokenizer.padding_side = orig_side

        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        prompt_len = input_ids.shape[1]

        was_training = self.k2_model.training
        self.k2_model.eval()
        out = self.k2_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=12,
            do_sample=False,
            pad_token_id=self.k2_tokenizer.pad_token_id,
            use_cache=True,
            output_scores=True,
            return_dict_in_generate=True,
        )
        if was_training:
            self.k2_model.train()

        out_ids = out.sequences if hasattr(out, "sequences") else out
        scores = getattr(out, "scores", None)

        verdicts: List[float] = []
        fail_flags: List[bool] = []
        confs: List[float] = []
        for b in range(len(items)):
            gen_txt = self.k2_tokenizer.decode(out_ids[b, prompt_len:], skip_special_tokens=True).upper()
            has_yes = "YES" in gen_txt
            has_no = "NO" in gen_txt
            is_fail = False
            if has_yes and not has_no:
                verdicts.append(1.0)
            elif has_no and not has_yes:
                verdicts.append(0.0)
            elif has_yes and has_no:
                verdicts.append(1.0 if gen_txt.find("YES") < gen_txt.find("NO") else 0.0)
            else:
                verdicts.append(0.0)
                is_fail = True
            fail_flags.append(is_fail)

            if scores and len(scores) > 0:
                step_probs = [
                    float(torch.softmax(s[b].float(), dim=-1).max().item())
                    for s in scores[:6]
                ]
                confs.append(sum(step_probs) / len(step_probs))
            else:
                confs.append(0.0 if is_fail else 1.0)
        return verdicts, fail_flags, confs

    def score_group(
        self,
        completions: List[str],
        question_text: str,
        reference_text: str,
        exact_target: Optional[str],
        eval_mode: str = "exact_or_judge",
        gen_lens: Optional[List[int]] = None,
        max_len_hits: Optional[List[float]] = None,
        min_thought_tokens: int = 70,
        judge_non_numeric_exact: bool = False,
        tool_stats: Optional[List[Dict[str, int]]] = None,
        tool_error_penalty: float = 0.10,
        max_tool_penalty: float = 0.30,
    ) -> Dict[str, Any]:
        """
        Оценивает группу из G ответов. Возвращает списки total_rewards, acc_rewards, fmt_rewards, judge_calls, yes_hits.
        """
        G = len(completions)
        fmt_rewards = [0.0] * G
        format_ok_flags = [0.0] * G
        acc_rewards = [0.0] * G
        math_exact_vals: List[float] = []
        judge_vals: List[float] = []
        judge_lens: List[float] = []
        pred_answers = [""] * G
        judge_indices: List[int] = []
        judge_item_pos: List[int] = []
        judge_items: List[Dict[str, str]] = []
        unique_judge_map: Dict[str, int] = {}

        if exact_target is not None and str(exact_target).strip().lower() in ("", "none", "nan", "null"):
            exact_target = None
        q_lower = question_text.strip().lower()
        for i, comp in enumerate(completions):
            tok_len_i = gen_lens[i] if (gen_lens is not None and i < len(gen_lens)) else max(1, len(comp) // 4)
            hit_max_i = bool(max_len_hits is not None and i < len(max_len_hits) and max_len_hits[i] >= 1.0)
            if eval_mode == "exact_str" and exact_target is not None:
                is_loop_s, _ = detect_degeneration_and_loop(comp)
                clean_s = comp.split("</think>", 1)[-1].strip() if "</think>" in comp else comp.strip()
                first_line = clean_s.splitlines()[0].strip() if clean_s else ""
                pred_answers[i] = first_line[:120]
                if is_loop_s:
                    fmt_rewards[i] = -0.5
                    format_ok_flags[i] = 0.0
                    acc_rewards[i] = 0.0
                else:
                    fmt_rewards[i] = 0.0
                    format_ok_flags[i] = 1.0 if first_line else 0.0
                    acc_rewards[i] = 1.0 if _grade_exact_str(first_line, exact_target) else 0.0
                math_exact_vals.append(acc_rewards[i])
                continue

            pred_ans, fmt_r, t_ok, a_ok = extract_answer_and_format_reward(comp, prompt_text=question_text)
            has_think_close = ("</think>" in comp)
            has_explicit_box = bool(_extract_boxed(comp))
            # Смягчаем штраф -0.2 -> -0.05 при обрыве только если модель успела вывести \boxed{}
            if hit_max_i and fmt_r == -0.2 and has_explicit_box:
                fmt_r = -0.05
            fmt_rewards[i] = fmt_r
            format_ok_flags[i] = 1.0 if (t_ok > 0.0 and a_ok > 0.0) else 0.0
            pred_answers[i] = pred_ans

            # Запрет ложных единиц при обрыве без </think> и без явного \boxed{...}, циклах и глитчах
            if (
                fmt_r <= -0.35
                or not pred_ans
                or ((not has_think_close) and (not has_explicit_box))
                or (len(pred_ans) > 15 and pred_ans.lower() in q_lower)
            ):
                acc_rewards[i] = 0.0
                if exact_target is not None:
                    math_exact_vals.append(0.0)
                continue

            det = check_deterministic(pred_ans, exact_target, question_text=question_text)
            if det is True:
                acc_rewards[i] = 1.0
                math_exact_vals.append(1.0)
                continue
            if det is False:
                acc_rewards[i] = 0.0
                math_exact_vals.append(0.0)
                continue

            if eval_mode == "exact" and exact_target is not None:
                # Если ответ в gt не численный и включён judge_non_numeric_exact -> отправляем K2-судье
                if not (judge_non_numeric_exact and _try_parse_number(exact_target) is None):
                    acc_rewards[i] = 0.0
                    math_exact_vals.append(0.0)
                    continue

            # Короткую халтуру (< min_thought_tokens при отсутствии точного совпадения) режем без судьи
            if tok_len_i < min_thought_tokens:
                acc_rewards[i] = 0.0
                if fmt_rewards[i] > 0.0:
                    fmt_rewards[i] = 0.0
                    format_ok_flags[i] = 0.0
                if exact_target is not None:
                    math_exact_vals.append(0.0)
                continue

            # Дедупликация одинаковых pred_ans в группе, чтобы не плодить шум и лишние вызовы судьи
            dedup_key = _normalize_math_str(pred_ans).lower() or pred_ans.strip().lower()
            if dedup_key not in unique_judge_map:
                unique_judge_map[dedup_key] = len(judge_items)
                judge_items.append({
                    "question_text": question_text,
                    "reference_text": reference_text,
                    "pred_answer": pred_ans,
                })
            judge_indices.append(i)
            judge_item_pos.append(unique_judge_map[dedup_key])

        judge_yes = 0
        judge_fails = 0
        unverified_count = 0
        ext_calls = 0
        k2_calls = 0
        if judge_items:
            n_j = len(judge_items)
            has_ext = bool(self._free_api_pool)
            has_k2 = (self.k2_model is not None and self.k2_tokenizer is not None)
            use_k2_first = has_k2 and ((not has_ext) or (random.random() < self.k2_prob))
            final_verdicts: List[float] = [0.0] * n_j

            if use_k2_first:
                k2_calls = n_j
                verdicts, fail_flags, confs = self._judge_batch_k2(judge_items)
                ext_jobs: List[Tuple[int, bool]] = []
                for k, (v, is_fail, conf) in enumerate(zip(verdicts, fail_flags, confs)):
                    final_verdicts[k] = v
                    if is_fail:
                        judge_fails += 1
                    low_conf = conf < self.k2_low_conf_thresh
                    if has_ext and (is_fail or low_conf or (self.gemma_audit_rate > 0.0 and random.random() < self.gemma_audit_rate)):
                        non_en = self._is_non_english(
                            f"{judge_items[k]['question_text']} {judge_items[k]['pred_answer']}"
                        )
                        ext_jobs.append((k, bool(non_en and (is_fail or low_conf))))
                if ext_jobs:
                    ext_calls += len(ext_jobs)
                    with ThreadPoolExecutor(max_workers=min(8, len(ext_jobs))) as pool:
                        futs = [
                            (
                                k,
                                pool.submit(
                                    self._judge_external_api,
                                    judge_items[k]["question_text"],
                                    judge_items[k]["reference_text"],
                                    judge_items[k]["pred_answer"],
                                    allow_paid,
                                ),
                            )
                            for k, allow_paid in ext_jobs
                        ]
                        for k, fut in futs:
                            ext_v = fut.result()
                            if ext_v is not None:
                                final_verdicts[k] = ext_v
            else:
                # Быстрый путь: параллельный опрос самой быстрой бесплатной API-судьи (с разведкой других)
                ext_calls += n_j
                with ThreadPoolExecutor(max_workers=min(8, n_j)) as pool:
                    futs = [
                        pool.submit(
                            self._judge_external_api,
                            it["question_text"],
                            it["reference_text"],
                            it["pred_answer"],
                            True,
                        )
                        for it in judge_items
                    ]
                    ext_results = [f.result() for f in futs]

                miss_indices = [k for k, r in enumerate(ext_results) if r is None]
                for k, r in enumerate(ext_results):
                    if r is not None:
                        final_verdicts[k] = r

                # Если все API недоступны и K2 отключена — помечаем батч как judge_unverified!
                if miss_indices and (not has_k2):
                    judge_fails += len(miss_indices)
                    unverified_count += len(miss_indices)
                # Fallback на локальный K2 только если K2 загружена
                if miss_indices and has_k2:
                    k2_calls += len(miss_indices)
                    miss_items = [judge_items[k] for k in miss_indices]
                    m_verdicts, m_fails, m_confs = self._judge_batch_k2(miss_items)
                    for k, v, is_fail, conf in zip(miss_indices, m_verdicts, m_fails, m_confs):
                        if is_fail:
                            judge_fails += 1
                        non_en = self._is_non_english(
                            f"{judge_items[k]['question_text']} {judge_items[k]['pred_answer']}"
                        )
                        if non_en and (is_fail or conf < self.k2_low_conf_thresh):
                            paid_v = self._judge_openrouter_api(
                                judge_items[k]["question_text"],
                                judge_items[k]["reference_text"],
                                judge_items[k]["pred_answer"],
                                models=self.paid_fallback_models,
                            )
                            final_verdicts[k] = paid_v if paid_v is not None else v
                        else:
                            final_verdicts[k] = v

            for idx, k in zip(judge_indices, judge_item_pos):
                v = final_verdicts[k]
                acc_rewards[idx] = v
                judge_vals.append(v)
                judge_lens.append(float(len(completions[idx])))
                if exact_target is not None:
                    math_exact_vals.append(v)
                if v > 0.5:
                    judge_yes += 1

        # Периодический аудит хвоста (~512 токенов) рассуждений и ответа через baidu/ernie-5.5-flash-preview:free
        if (
            self.openrouter_api_key
            and self.ernie_reasoning_audit_rate > 0.0
            and random.random() < self.ernie_reasoning_audit_rate
        ):
            cand_indices = [i for i in range(G) if fmt_rewards[i] > -0.35 and pred_answers[i]]
            if cand_indices:
                ci = random.choice(cand_indices)
                think_txt = completions[ci].split("</think>", 1)[0] if "</think>" in completions[ci] else completions[ci]
                if len(think_txt) >= 80:
                    ext_calls += 1
                    v_ernie = self._audit_reasoning_ernie(
                        question_text=question_text,
                        reference_text=reference_text,
                        reasoning_tail=think_txt[-2100:],
                        pred_answer=pred_answers[ci],
                    )
                    if v_ernie is not None:
                        if exact_target is not None and acc_rewards[ci] >= 0.99:
                            # Если ответ точный, но рассуждение плохое/бредовое — снижаем награду
                            if v_ernie < 0.99:
                                acc_rewards[ci] = max(0.3, v_ernie)
                        else:
                            acc_rewards[ci] = v_ernie

        # Если Acc == 0 и ответ короче min_thought_tokens (короткая халтура) -> не начисляем бонус за формат (Fmt = 0.0)
        for i in range(G):
            tok_len_i = gen_lens[i] if (gen_lens is not None and i < len(gen_lens)) else max(1, len(completions[i]) // 4)
            if acc_rewards[i] <= 0.0 and tok_len_i < min_thought_tokens and fmt_rewards[i] > 0.0:
                fmt_rewards[i] = 0.0
                format_ok_flags[i] = 0.0

        tool_penalties = [0.0] * G
        if tool_stats is not None:
            for i in range(min(G, len(tool_stats))):
                pen = 0.0
                n_err = int(tool_stats[i].get("errors", 0))
                if n_err > 0 and tool_error_penalty > 0.0:
                    pen += min(float(max_tool_penalty), float(tool_error_penalty) * n_err)
                # Штраф за галлюцинацию <tool_response> самой моделью
                if int(tool_stats[i].get("protocol_errors", 0)) > 0:
                    pen += 0.40
                # Штраф за незакрытый тег <tool_call>
                comp_i = completions[i] or ""
                if comp_i.count("<tool_call") != comp_i.count("</tool_call>"):
                    pen += 0.15
                if pen > 0.0:
                    tool_penalties[i] = -pen
                    fmt_rewards[i] += tool_penalties[i]

        total_rewards = [fmt_rewards[i] + acc_rewards[i] for i in range(G)]
        return {
            "judge_unverified": (unverified_count > 0),
            "tool_penalties": tool_penalties,
            "total_rewards": total_rewards,
            "acc_rewards": acc_rewards,
            "fmt_rewards": fmt_rewards,
            "format_ok_flags": format_ok_flags,
            "math_exact_vals": math_exact_vals,
            "judge_vals": judge_vals,
            "judge_lens": judge_lens,
            "pred_answers": pred_answers,
            "judge_calls": k2_calls,
            "judge_yes": judge_yes,
            "judge_fails": judge_fails,
            "ext_calls": ext_calls,
        }

    def localize_first_error_step(
        self,
        question_text: str,
        reference_solution: str,
        student_steps: List[str],
        model_override: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Optional[int]:
        """Reference-Guided Diff: возвращает 1-based индекс первого ошибочного шага (0 = всё верно, None = сбой)."""
        if not student_steps or not self.openrouter_api_key:
            return None
        prompt = STEP_ERROR_LOC_PROMPT.format(
            question_text=question_text[:900],
            reference_solution=reference_solution[:1800],
            n_steps=len(student_steps),
            numbered_steps=format_numbered_steps(student_steps)[:2400],
        )
        models = [model_override] if model_override else [m for p, m in self._select_free_judge_order() if p == "openrouter"]
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.openrouter_api_key}", "Content-Type": "application/json"}
        for mdl in models:
            key = ("openrouter", mdl)
            req_t = float(timeout) if timeout is not None else max(6.0, self._get_adaptive_timeout(key) * 1.5)
            payload = json.dumps({
                "model": mdl,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 512,
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=req_t) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                dt = time.perf_counter() - t0
                choices = data.get("choices", [])
                msg = (choices[0].get("message", {}) or {}) if choices else {}
                step_idx = parse_step_error_json(msg.get("content", "") or "", len(student_steps))
                if step_idx is None and msg.get("reasoning"):
                    step_idx = parse_step_error_json(msg["reasoning"][-400:], len(student_steps))
                self._record_api_outcome(key, ok=(step_idx is not None), elapsed=dt)
                if step_idx is not None:
                    return step_idx
            except Exception:
                self._record_api_outcome(key, ok=False, elapsed=time.perf_counter() - t0)
        return None

    def measure_judge_false_positive(self, exact_samples: List[Dict[str, str]]) -> float:
        """
        Контроль галлюцинаций судьи: прогоняет K2-Judge на примерах, где детерминированная проверка
        заведомо дала False (неправильный численный ответ), и возвращает долю ложных 'YES'.
        """
        if self.k2_model is None or self.k2_tokenizer is None:
            return 0.0
        wrong_items = [
            it for it in exact_samples
            if it.get("exact_target") and check_deterministic(it["pred_answer"], it["exact_target"]) is False
        ]
        if not wrong_items:
            return 0.0
        verdicts, _, _ = self._judge_batch_k2(wrong_items)
        return float(sum(1 for v in verdicts if v > 0.5) / len(verdicts))
