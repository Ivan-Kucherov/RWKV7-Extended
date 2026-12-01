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


def detect_degeneration_and_loop(text: str) -> Tuple[bool, str]:
    """
    Детектор зацикливания (включая счётные циклы вроде 460e^27, 470e^28)
    и символьного бреда в конце <think>.
    """
    if not text:
        return False, ""

    # 1. Число-нормализованный детектор 4-грамм по всему тексту
    norm = re.sub(r"\d+", "#", text)
    toks = re.findall(r"[a-zA-Zа-яА-Я_#+\-*/^.=()]+", norm)
    if len(toks) >= 45:
        ng4 = [tuple(toks[j : j + 4]) for j in range(len(toks) - 3)]
        if len(set(ng4)) / max(1, len(ng4)) < 0.35:
            return True, "norm_loop"

    # 2. Детектор бреда в конце рассуждений (слипшиеся/многозначные степени или отсутствие нормальных слов)
    think_part = text.split("</think>", 1)[0] if "</think>" in text else text
    tail = think_part[-400:]
    words = re.findall(r"[a-zA-Zа-яА-Я]{3,}", tail)
    # Многозначные показатели (вроде 460e^27, x^28) — почти всегда счётный бред
    gib_high_exp = re.findall(r"(?:\d+[a-zA-Z]\^\d{2,}|[a-zA-Z]\^\d{2,})", tail)
    if len(gib_high_exp) >= 10:
        return True, "gibberish_tail"
    # Обычные степени (без линейных 5b, 3j) считаем бредом только при нехватке связного текста или экстремальной плотности
    gib_tokens = re.findall(r"(?:\d+[a-zA-Z]\^\d+|[a-zA-Z]\^\d+)", tail)
    if (len(gib_tokens) >= 12 and len(words) < 8) or len(gib_tokens) >= 24:
        return True, "gibberish_tail"
    if len(tail) >= 160 and len(words) < 4:
        return True, "no_words_tail"

    return False, ""


def extract_answer_and_format_reward(completion_text: str) -> Tuple[str, float, float, float]:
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

    # Проверка циклов и бреда
    is_loop, _ = detect_degeneration_and_loop(text)
    if is_loop:
        return "", -0.5, 0.0, 0.0

    if "</think>" in text:
        think_body, after_think = text.split("</think>", 1)
        think_body = think_body.strip()
        after_think = after_think.strip()
        if len(think_body) >= 40:
            think_ok = 0.1
    else:
        after_think = text.strip()
        # Незакрытый </think> — штраф -0.2, но ответ всё равно пытаемся извлечь из fallback
        boxed_fb = _extract_boxed(text)
        pred_fb = boxed_fb[-1].strip() if boxed_fb else ""
        if not pred_fb:
            lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
            pred_fb = lines[-1] if lines else ""
        return pred_fb, -0.2, 0.0, 0.0

    pred_answer = ""
    boxed_think = _extract_boxed(think_body)
    boxed = _extract_boxed(after_think)
    if len(boxed_think) > 3 or len(boxed) > 1:
        return (boxed[-1].strip() if boxed else ""), -0.3, 0.0, 0.0
    if boxed:
        pred_answer = boxed[-1].strip()
    else:
        ans_matches = re.findall(r"<answer>(.*?)</answer>", after_think, flags=re.DOTALL | re.IGNORECASE)
        if ans_matches:
            pred_answer = ans_matches[-1].strip()
        elif after_think:
            lines = [ln.strip() for ln in after_think.splitlines() if ln.strip()]
            pred_answer = lines[-1] if lines else ""
            pred_answer = re.sub(r"^(?:Answer|Ответ|Итого|Result)\s*:\s*", "", pred_answer, flags=re.IGNORECASE).strip()

    if pred_answer and 1 <= len(after_think) <= 450 and "User:" not in after_think:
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
    s = s.replace("$", "").replace("\\(", "").replace("\\)", "").replace("−", "-")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    for _ in range(3):
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    for _ in range(3):
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = s.replace("\\pi", "pi")
    s = s.replace("^", "**")
    s = re.sub(r"\s+", "", s)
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


def check_deterministic(pred_answer: str, exact_target: Optional[str]) -> Optional[bool]:
    """
    Быстрая детерминированная проверка:
      - True: точное совпадение (строковое, числовое |diff| < 1e-4, или символьное через SymPy)
      - False: оба распарсились как числа, но числа разные
      - None: неоднозначно (нужен LLM-Judge)
    """
    if not exact_target or not pred_answer:
        return None

    norm_p = _normalize_math_str(pred_answer)
    norm_g = _normalize_math_str(exact_target)
    if not norm_p or not norm_g:
        return None
    if norm_p.lower() == norm_g.lower():
        return True

    num_p = _try_parse_number(pred_answer)
    num_g = _try_parse_number(exact_target)
    if num_p is not None and num_g is not None:
        return abs(num_p - num_g) < 1e-4

    # Если эталон — чистое число, а в ответе после числа остались единицы измерения (напр. 10000 kgs)
    if num_g is not None and num_p is None:
        m_unit = re.fullmatch(
            r"[\(\[$€£]*([+-]?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)[\)\]]*(?:[a-zA-Zа-яА-Я°%]+(?:/[a-zA-Zа-яА-Я]+)?)?",
            norm_p,
        )
        if m_unit:
            tail_unit = norm_p[m_unit.end(1) :].lower().strip(")]}")
            if tail_unit not in {"pi", "e", "i"}:
                try:
                    val_str = m_unit.group(1)
                    num_p_unit = float(Fraction(val_str)) if "/" in val_str else float(val_str)
                    return abs(num_p_unit - num_g) < 1e-4
                except Exception:
                    pass

    if HAS_SYMPY and len(norm_p) <= 80 and len(norm_g) <= 80:
        try:
            expr_p = parse_expr(norm_p, transformations=_SYMPY_TRANSFORMS)
            expr_g = parse_expr(norm_g, transformations=_SYMPY_TRANSFORMS)
            diff = sp.simplify(expr_p - expr_g)
            if diff == 0:
                return True
        except Exception:
            pass

    return None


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
        gemma_audit_rate: float = 0.05,
        k2_low_conf_thresh: float = 0.70,
        k2_prob: float = 0.25,
        api_explore_prob: float = 0.30,
        api_timeout: float = 10.0,
        ernie_reasoning_audit_rate: float = 0.15,
        ernie_model: str = "baidu/ernie-5.5-flash-preview:free",
    ):
        _load_dotenv_if_needed()
        self.k2_model = k2_model
        self.k2_tokenizer = k2_tokenizer
        self.device = device
        self.gemma_api_key = gemma_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        self.gemma_model = gemma_model if gemma_model.startswith("models/") else f"models/{gemma_model}"
        self.openrouter_api_key = openrouter_api_key or os.environ.get("OPENROUTER_API_KEY") or ""
        self.openrouter_models = list(
            openrouter_models
            or [
                "baidu/ernie-5.5-flash-preview:free",
                "google/gemma-4-31b-it:free",
                "nvidia/nemotron-3.5-lightning:free",
            ]
        )
        # Платный резерв вызывается только в последнюю очередь при низкой уверенности K2 на неанглийском тексте
        self.paid_fallback_models = list(
            paid_fallback_models
            or [
                "upstage/solar-mini-4-5",
                "qwen/qwen3.7-flash",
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
        if "PARTIAL" in u:
            return 0.5
        has_yes = "YES" in u
        has_no = "NO" in u
        if has_yes and (not has_no or u.find("YES") < u.find("NO")):
            return 1.0
        if has_no:
            return 0.0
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
                verdict = self._parse_yes_no(msg["reasoning"])
            return verdict
        except Exception:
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
            return max(3.0, min(self.api_timeout * 1.5, st["ema_sec"] * 1.30))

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

        q_lower = question_text.strip().lower()
        for i, comp in enumerate(completions):
            tok_len_i = gen_lens[i] if (gen_lens is not None and i < len(gen_lens)) else max(1, len(comp) // 4)
            hit_max_i = bool(max_len_hits is not None and i < len(max_len_hits) and max_len_hits[i] >= 1.0)
            pred_ans, fmt_r, t_ok, a_ok = extract_answer_and_format_reward(comp)
            # Обрыв на лимите токенов без зацикливания ("честный поиск"): 0.00 вместо жёсткого штрафа
            if hit_max_i and fmt_r == -0.2:
                fmt_r = 0.0
            fmt_rewards[i] = fmt_r
            format_ok_flags[i] = 1.0 if (t_ok > 0.0 and a_ok > 0.0) else 0.0
            pred_answers[i] = pred_ans

            # Защита от Reward Hacking / циклов / повторов </think>: пустой ответ, цикл или копипаст вопроса -> 0 без судьи
            if fmt_r <= -0.35 or not pred_ans or (len(pred_ans) > 15 and pred_ans.lower() in q_lower):
                acc_rewards[i] = 0.0
                if exact_target is not None:
                    math_exact_vals.append(0.0)
                continue

            det = check_deterministic(pred_ans, exact_target)
            if det is True:
                acc_rewards[i] = 1.0
                math_exact_vals.append(1.0)
                continue
            if det is False and eval_mode == "exact":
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
        ext_calls = 0
        k2_calls = 0
        if judge_items:
            n_j = len(judge_items)
            has_ext = bool(self._free_api_pool)
            use_k2_first = (not has_ext) or (random.random() < self.k2_prob)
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
                            False,
                        )
                        for it in judge_items
                    ]
                    ext_results = [f.result() for f in futs]

                miss_indices = [k for k, r in enumerate(ext_results) if r is None]
                for k, r in enumerate(ext_results):
                    if r is not None:
                        final_verdicts[k] = r

                # Fallback на локальный K2 только для элементов, где бесплатные API не ответили
                if miss_indices:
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

        total_rewards = [fmt_rewards[i] + acc_rewards[i] for i in range(G)]
        return {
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

    def measure_judge_false_positive(self, exact_samples: List[Dict[str, str]]) -> float:
        """
        Контроль галлюцинаций судьи: прогоняет K2-Judge на примерах, где детерминированная проверка
        заведомо дала False (неправильный численный ответ), и возвращает долю ложных 'YES'.
        """
        wrong_items = [
            it for it in exact_samples
            if it.get("exact_target") and check_deterministic(it["pred_answer"], it["exact_target"]) is False
        ]
        if not wrong_items:
            return 0.0
        verdicts, _, _ = self._judge_batch_k2(wrong_items)
        return float(sum(1 for v in verdicts if v > 0.5) / len(verdicts))
