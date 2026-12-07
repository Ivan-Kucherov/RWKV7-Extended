# benchmarks\eval_judges.py
# eval_judges.py
# =============================================================================
# НЕЗАВИСИМЫЙ БЕНЧМАРК СУДЕЙ ФАЗЫ 3 (СКОРОСТЬ, НАДЁЖНОСТЬ, PRECISION / RECALL / F1)
# =============================================================================
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"

import re
import json
import time
import random
import argparse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM
from src.phase3_verifier import JUDGE_PROMPT_TEMPLATE, _load_dotenv_if_needed


# =============================================================================
# 1. ГЕНЕРАЦИЯ КОНТРОЛЬНОГО НАБОРА ИЗ РЕАЛЬНЫХ ЗАДАЧ PHASE3_UNIFIED
# =============================================================================

def _make_equivalent_answer(target: str, lang: str) -> str:
    t = target.strip()
    m_frac = re.fullmatch(r"([+-]?\d+)/(\d+)", t)
    if m_frac:
        num, den = int(m_frac.group(1)), int(m_frac.group(2))
        if den != 0:
            val = num / den
            if abs(val * 10000 - round(val * 10000)) < 1e-6:
                return f"{val:g}"
            return f"\\frac{{{num}}}{{{den}}}"
    m_int = re.fullmatch(r"([+-]?\d+)", t)
    if m_int:
        v = int(m_int.group(1))
        return f"Итоговый ответ равен {v}.0" if lang == "ru" else f"The final result is {v}.0"
    return f"Ответ: {t}" if lang == "ru" else f"Final answer: {t}"


def _make_wrong_answers(question: str, target: str, lang: str, rng: random.Random) -> Tuple[str, str]:
    t = target.strip()
    m_int = re.fullmatch(r"([+-]?\d+)", t)
    if m_int:
        v = int(m_int.group(1))
        delta = rng.choice([-2, -1, 1, 2, 10])
        near_miss = str(v + delta if v + delta != v else v + 1)
    else:
        m_num = re.search(r"([+-]?\d+(?:\.\d+)?)", t)
        if m_num:
            fv = float(m_num.group(1))
            near_miss = t.replace(m_num.group(1), f"{fv + 1.0:g}", 1)
        else:
            near_miss = f"{t} + 1"

    q_nums = [x for x in re.findall(r"\b\d+(?:\.\d+)?\b", question) if x != t]
    distractor = q_nums[0] if q_nums else ("42" if t != "42" else "17")
    plausible = (
        f"После вычислений получаем {distractor}"
        if lang == "ru"
        else f"After simplifying all terms, we get {distractor}"
    )
    return near_miss, plausible


def build_judge_benchmark_cases(
    parquet_path: str,
    n_tasks: int = 24,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    df = pd.read_parquet(parquet_path)
    df = df[df["exact_target"].notna()].copy()
    df["exact_target"] = df["exact_target"].astype(str).str.strip()
    df = df[df["exact_target"].str.len().between(1, 24)].reset_index(drop=True)

    target_sources = ["gsm8k_grpo", "math_8k", "minerva_math_ru", "orca_math_ru", "openmath_instruct_2"]
    avail = [s for s in target_sources if (df["source"] == s).any()]
    if not avail:
        avail = sorted(df["source"].unique().tolist())

    per_src = max(1, n_tasks // len(avail))
    rng = random.Random(seed)
    cases: List[Dict[str, Any]] = []

    for src in avail:
        sub = df[df["source"] == src]
        idxs = list(range(len(sub)))
        rng.shuffle(idxs)
        picked = 0
        for idx in idxs:
            rec = sub.iloc[idx]
            msgs = json.loads(rec["prompt"]) if isinstance(rec["prompt"], str) else rec["prompt"]
            q = "\n".join(str(m.get("content", "")).strip() for m in msgs if isinstance(m, dict) and m.get("role") == "user")
            if not q or len(q) > 700:
                continue
            tgt = str(rec["exact_target"]).strip()
            ref = str(rec.get("reference_text", "")).strip()
            ref_with_ans = f"{ref[-220:]}\nFinal answer: {tgt}" if ref else tgt
            lang = "ru" if (str(rec.get("lang", "")) == "ru" or any("а" <= c.lower() <= "я" for c in q)) else "en"

            eq_ans = _make_equivalent_answer(tgt, lang)
            near_ans, plaus_ans = _make_wrong_answers(q, tgt, lang, rng)

            variants = [
                ("TP_exact", tgt, 1.0),
                ("TP_equiv", eq_ans, 1.0),
                ("TN_nearmiss", near_ans, 0.0),
                ("TN_plausible", plaus_ans, 0.0),
            ]
            for v_tag, pred_s, expected in variants:
                cases.append({
                    "id": f"{src}_{picked}_{v_tag}",
                    "source": src,
                    "lang": lang,
                    "variant": v_tag,
                    "question_text": q,
                    "reference_text": ref_with_ans,
                    "pred_answer": pred_s,
                    "expected": expected,
                })
            picked += 1
            if picked >= per_src:
                break

    return cases[: n_tasks * 4]


# =============================================================================
# 2. ВЫЗОВ ОТДЕЛЬНЫХ МОДЕЛЕЙ-СУДЕЙ (С ФИКСАЦИЕЙ ТАЙМАУТА И REASONING-ХВОСТА)
# =============================================================================

def parse_verdict(txt: str) -> Optional[float]:
    u = (txt or "").upper()
    if not u.strip():
        return None
    # Ищем явный тег VERDICT: YES / NO в конце или по всему ответу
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


def call_openrouter_judge(
    api_key: str,
    model_name: str,
    prompt: str,
    timeout: float = 12.0,
    max_tokens: int = 256,
) -> Tuple[Optional[float], float, str]:
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        dt = time.perf_counter() - t0
        data = json.loads(raw)
        if "error" in data:
            return None, dt, f"api_err:{data['error'].get('code', '')}"
        choices = data.get("choices", [])
        if not choices:
            return None, dt, "empty_choices"
        msg = choices[0].get("message", {}) or {}
        content = msg.get("content", "") or ""
        reasoning = msg.get("reasoning", "") or ""
        v = parse_verdict(content)
        if v is None and reasoning:
            v = parse_verdict(reasoning[-300:])
        if v is None:
            return None, dt, f"unparsed(len_c={len(content)},len_r={len(reasoning)})"
        return v, dt, "ok"
    except Exception as e:
        dt = time.perf_counter() - t0
        return None, dt, f"exc:{type(e).__name__}"


def call_gemma_judge(
    api_key: str,
    model_name: str,
    prompt: str,
    timeout: float = 12.0,
) -> Tuple[Optional[float], float, str]:
    mdl = model_name if model_name.startswith("models/") else f"models/{model_name}"
    url = f"https://generativelanguage.googleapis.com/v1beta/{mdl}:generateContent?key={api_key}"
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        dt = time.perf_counter() - t0
        data = json.loads(raw)
        cands = data.get("candidates", [])
        if not cands:
            return None, dt, "no_candidates"
        parts = cands[0].get("content", {}).get("parts", [])
        ans_parts = [p.get("text", "") for p in parts if not p.get("thought", False)]
        txt = "".join(ans_parts) or "".join(p.get("text", "") for p in parts)
        v = parse_verdict(txt)
        if v is None:
            return None, dt, f"unparsed(len={len(txt)})"
        return v, dt, "ok"
    except Exception as e:
        dt = time.perf_counter() - t0
        return None, dt, f"exc:{type(e).__name__}"


@torch.no_grad()
def eval_local_k2(
    k2_path: str,
    cases: List[Dict[str, Any]],
    batch_size: int = 8,
) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(k2_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    model = K2HorizonForCausalLM(K2HorizonConfig())
    sf = os.path.join(k2_path, "model-00000-of-00001.safetensors")
    if os.path.exists(sf):
        model.load_state_dict(load_file(sf, device="cpu"), strict=False)
    model = model.to(device=device, dtype=torch.bfloat16)
    model.eval()

    # Прогрев
    warm = tok(["VERDICT: YES"], return_tensors="pt").to(device)
    _ = model.generate(**warm, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)

    preds: List[Optional[float]] = []
    latencies: List[float] = []
    statuses: List[str] = []

    for s in range(0, len(cases), batch_size):
        sub = cases[s : s + batch_size]
        prompts = [
            JUDGE_PROMPT_TEMPLATE.format(
                question_text=c["question_text"][:400],
                reference_text=c["reference_text"][:300],
                pred_answer=c["pred_answer"][:120],
            )
            for c in sub
        ]
        orig_side = tok.padding_side
        tok.padding_side = "left"
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        tok.padding_side = orig_side
        p_len = enc["input_ids"].shape[1]

        t0 = time.perf_counter()
        out = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=12,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        dt_per_item = (time.perf_counter() - t0) / max(1, len(sub))

        for b in range(len(sub)):
            txt = tok.decode(out[b, p_len:], skip_special_tokens=True)
            v = parse_verdict(txt)
            preds.append(v)
            latencies.append(dt_per_item)
            statuses.append("ok" if v is not None else "unparsed")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summarize_judge_results("local:K2-Horizon-0.9B", cases, preds, latencies, statuses)


# =============================================================================
# 3. АГРЕГАЦИЯ МЕТРИК И ОТЧЁТ
# =============================================================================

def summarize_judge_results(
    name: str,
    cases: List[Dict[str, Any]],
    preds: List[Optional[float]],
    latencies: List[float],
    statuses: List[str],
) -> Dict[str, Any]:
    tp = fp = tn = fn = fails = 0
    ru_ok = ru_tot = 0
    en_ok = en_tot = 0
    ok_lats: List[float] = []

    for c, p, dt, st in zip(cases, preds, latencies, statuses):
        if p is None:
            fails += 1
            continue
        ok_lats.append(dt)
        exp = c["expected"] > 0.5
        got = p > 0.5
        if exp and got:
            tp += 1
        elif (not exp) and got:
            fp += 1
        elif (not exp) and (not got):
            tn += 1
        else:
            fn += 1

        if c["lang"] == "ru":
            ru_tot += 1
            ru_ok += int(exp == got)
        else:
            en_tot += 1
            en_ok += int(exp == got)

    valid = tp + fp + tn + fn
    acc = (100.0 * (tp + tn) / valid) if valid > 0 else 0.0
    prec = (100.0 * tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (100.0 * tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fp_rate = (100.0 * fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    s_lats = sorted(ok_lats) if ok_lats else sorted(latencies)
    p50 = s_lats[len(s_lats) // 2] if s_lats else 0.0
    p90 = s_lats[min(len(s_lats) - 1, int(len(s_lats) * 0.90))] if s_lats else 0.0
    mean_lat = (sum(ok_lats) / len(ok_lats)) if ok_lats else (sum(latencies) / max(1, len(latencies)))

    err_counts: Dict[str, int] = {}
    for st in statuses:
        if st != "ok":
            err_counts[st] = err_counts.get(st, 0) + 1

    return {
        "model": name,
        "total": len(cases),
        "valid": valid,
        "fail_pct": round(100.0 * fails / max(1, len(cases)), 1),
        "acc_pct": round(acc, 1),
        "f1_pct": round(f1, 1),
        "prec_pct": round(prec, 1),
        "rec_pct": round(rec, 1),
        "fp_rate_pct": round(fp_rate, 1),
        "en_acc_pct": round(100.0 * en_ok / max(1, en_tot), 1) if en_tot else 0.0,
        "ru_acc_pct": round(100.0 * ru_ok / max(1, ru_tot), 1) if ru_tot else 0.0,
        "p50_sec": round(p50, 2),
        "p90_sec": round(p90, 2),
        "mean_sec": round(mean_lat, 2),
        "errors": err_counts,
    }


def main():
    parser = argparse.ArgumentParser(description="Бенчмарк судей Фазы 3 (скорость и качество)")
    parser.add_argument("--parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_unified.parquet")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--n_tasks", type=int, default=20, help="Число исходных задач (x4 вариантов = 80 кейсов на судью)")
    parser.add_argument("--timeout", type=float, default=12.0, help="Жёсткий таймаут одного API-запроса (сек)")
    parser.add_argument("--workers", type=int, default=4, help="Параллельные запросы к одному API-судье")
    parser.add_argument("--skip_k2", action="store_true", help="Не тестировать локальный K2-0.9B")
    parser.add_argument("--out_dir", type=str, default=r"benchmarks\judges_eval")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    _load_dotenv_if_needed()
    os.makedirs(args.out_dir, exist_ok=True)
    or_key = os.environ.get("OPENROUTER_API_KEY", "")
    gm_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""

    print(f"[Init] Формирование контрольного набора ({args.n_tasks} задач x 4 = {args.n_tasks * 4} кейсов)...")
    cases = build_judge_benchmark_cases(args.parquet, n_tasks=args.n_tasks, seed=args.seed)
    print(f"  ✓ Готово: {len(cases)} кейсов (EN={sum(1 for c in cases if c['lang']=='en')}, RU={sum(1 for c in cases if c['lang']=='ru')})")

    all_summaries: List[Dict[str, Any]] = []

    # 1. Локальный K2-Horizon 0.9B
    if not args.skip_k2 and os.path.exists(args.k2_path):
        print("\n[Eval] Тестирование локального K2-Horizon-0.9B...")
        res_k2 = eval_local_k2(args.k2_path, cases, batch_size=8)
        all_summaries.append(res_k2)
        print(
            f"  -> F1={res_k2['f1_pct']:.1f}% | Acc={res_k2['acc_pct']:.1f}% (FP={res_k2['fp_rate_pct']:.1f}%) | "
            f"p50={res_k2['p50_sec']:.2f}s | fail={res_k2['fail_pct']:.1f}%"
        )

    # 2. Пул API-судей (текущие + 4 новых кандидата)
    api_candidates: List[Tuple[str, str]] = []
    if or_key:
        for mdl in [
            "recursive/flint-v1.1:free",
            "nvidia/nemotron-3.5-super-vl:free",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "deepseek/deepseek-v4-flash-0731",
            "baidu/ernie-5.5-flash-preview:free",
            "google/gemma-4-31b-it:free",
            "nvidia/nemotron-3.5-lightning:free",
        ]:
            api_candidates.append(("openrouter", mdl))
    if gm_key:
        api_candidates.append(("gemma", "models/gemma-4-31b-it"))
        api_candidates.append(("gemma", "models/gemma-4-26b-a4b-it"))

    prompts = [
        JUDGE_PROMPT_TEMPLATE.format(
            question_text=c["question_text"][:600],
            reference_text=c["reference_text"][:400],
            pred_answer=c["pred_answer"][:160],
        )
        for c in cases
    ]

    for provider, mdl in api_candidates:
        tag = f"{provider}:{mdl}"
        print(f"\n[Eval] Тестирование {tag} (timeout={args.timeout}s, workers={args.workers})...")
        # Быстрая проверка доступности (probe на 1-м кейсе)
        if provider == "openrouter":
            v0, dt0, st0 = call_openrouter_judge(or_key, mdl, prompts[0], timeout=args.timeout)
        else:
            v0, dt0, st0 = call_gemma_judge(gm_key, mdl, prompts[0], timeout=args.timeout)

        if v0 is None and st0.startswith(("api_err:404", "api_err:400")):
            print(f"  [Skip] Модель недоступна ({st0})")
            continue

        preds: List[Optional[float]] = [None] * len(cases)
        lats: List[float] = [0.0] * len(cases)
        stats: List[str] = [""] * len(cases)
        preds[0], lats[0], stats[0] = v0, dt0, st0

        def _worker(idx: int):
            if provider == "openrouter":
                return idx, call_openrouter_judge(or_key, mdl, prompts[idx], timeout=args.timeout)
            return idx, call_gemma_judge(gm_key, mdl, prompts[idx], timeout=args.timeout)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for idx, (vi, dti, sti) in pool.map(_worker, range(1, len(cases))):
                preds[idx], lats[idx], stats[idx] = vi, dti, sti

        summary = summarize_judge_results(tag, cases, preds, lats, stats)
        all_summaries.append(summary)
        print(
            f"  -> F1={summary['f1_pct']:.1f}% | Acc={summary['acc_pct']:.1f}% (EN={summary['en_acc_pct']:.0f}%, RU={summary['ru_acc_pct']:.0f}%, FP={summary['fp_rate_pct']:.1f}%) | "
            f"p50={summary['p50_sec']:.2f}s, p90={summary['p90_sec']:.2f}s | fail={summary['fail_pct']:.1f}% {summary['errors']}"
        )

    # Сохраняем JSON и сводную таблицу report_judges.md
    json_path = os.path.join(args.out_dir, "judges_benchmark.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)

    # Сортируем по F1 (убыв.), затем по p50 задержке (возр.)
    ranked = sorted(all_summaries, key=lambda x: (-x["f1_pct"], x["fail_pct"], x["p50_sec"]))
    lines = [
        "# Независимая оценка судей Фазы 3 (Скорость и Качество)\n",
        f"- **Кейсов на модель:** {len(cases)} ({args.n_tasks} задач × 4: `TP_exact`, `TP_equiv`, `TN_nearmiss`, `TN_plausible`)",
        f"- **Таймаут запроса:** {args.timeout}s | **Обновлено:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        "| Модель | F1 % | Acc % | EN / RU Acc | False Pos % | Fail/Timeout % | p50 (s) | p90 (s) | Mean (s) |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in ranked:
        lines.append(
            f"| **{r['model']}** | {r['f1_pct']:.1f}% | {r['acc_pct']:.1f}% | "
            f"{r['en_acc_pct']:.0f}% / {r['ru_acc_pct']:.0f}% | {r['fp_rate_pct']:.1f}% | "
            f"{r['fail_pct']:.1f}% | {r['p50_sec']:.2f} | {r['p90_sec']:.2f} | {r['mean_sec']:.2f} |"
        )

    rep_path = os.path.join(args.out_dir, "report_judges.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[Done] Отчёт сохранён: {rep_path}")


if __name__ == "__main__":
    main()