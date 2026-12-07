import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple


_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_ROLE_RE = re.compile(r"(?:^|\n)\s*(?:User|Assistant|System)\s*:", re.IGNORECASE)
_FRAC_RE = re.compile(r"\\(?:d|t)?frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}")

_TOPIC_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("Memory Callback", re.compile(r"Earlier in this session|\[Task #|recall .* from .*memory", re.I)),
    ("НОК / LCM", re.compile(r"\bнок\b|\blcm\b|наименьшее общее кратное|least common multiple", re.I)),
    ("НОД / GCD", re.compile(r"\bнод\b|\bgcd\b|наибольший общий делитель|greatest common divisor", re.I)),
    ("Делители / Простые", re.compile(r"делител|divisor|prime factor|разложени.*множител|простых", re.I)),
    ("Остатки / Mod", re.compile(r"остаток|remainder|\bmod\b|\\pmod|делится на", re.I)),
    ("Прогрессии / Ряды", re.compile(r"прогресси|arithmetic sequence|geometric sequence|сумму первых|n-й член", re.I)),
    ("Проценты / Деньги", re.compile(r"процент|%|\$|скидк|discount|tax|налог|стоимост|cost|price|spent", re.I)),
    ("Уравнения / Системы", re.compile(r"уравнени|систем|equation|solve for|корн|roots|квадратн", re.I)),
    ("Комбинаторика", re.compile(r"способ|комбинац|перестанов|сочетан|трехзначн|трёхзначн|палиндром|ways|arrange|digit", re.I)),
    ("Вероятность", re.compile(r"вероятност|probability|случайн|random|кубик|монет|dice|coin", re.I)),
    ("Геометрия", re.compile(r"треугольник|площад|периметр|окружност|радиус|угол|triangle|area|perimeter|circle", re.I)),
    ("Движение / Работа", re.compile(r"скорост|расстояни|труб|бассейн|совместн|speed|distance|pipe|tank|rate", re.I)),
    ("Логарифмы / Степени", re.compile(r"\\log|логарифм|степен|корен|\\sqrt|exponent|power", re.I)),
]


class RolloutAnalyzer:
    """Анализатор rollouts.jsonl для Фазы 3 GRPO (датасеты, темы, динамика, PERSIST vs CLEAN, таксономия ошибок)."""

    @staticmethod
    def parse_number(raw: Any) -> Optional[float]:
        if raw is None:
            return None
        s = str(raw).strip()
        if not s:
            return None
        s = s.replace("\\$", "").replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
        if s.endswith("%"):
            s = s[:-1]
        m_frac = _FRAC_RE.fullmatch(s)
        if m_frac:
            num, den = float(m_frac.group(1)), float(m_frac.group(2))
            return (num / den) if abs(den) > 1e-12 else None
        if "/" in s and s.count("/") == 1:
            parts = s.split("/")
            try:
                num, den = float(parts[0]), float(parts[1])
                return (num / den) if abs(den) > 1e-12 else None
            except ValueError:
                pass
        try:
            val = float(s)
            return val if math.isfinite(val) else None
        except ValueError:
            return None

    @staticmethod
    def detect_lang(text: str) -> str:
        if not text:
            return "other"
        n_cyr = len(_CYRILLIC_RE.findall(text))
        return "ru" if n_cyr >= 3 else "en"

    @staticmethod
    def detect_topics(question_text: str) -> List[str]:
        matched = [name for name, pat in _TOPIC_PATTERNS if pat.search(question_text or "")]
        return matched if matched else ["Прочее / Общая алгебра"]

    @staticmethod
    def has_repetition_loop(text: str) -> bool:
        if not text or len(text) < 160:
            return False
        words = text.split()
        if len(words) >= 24:
            ngrams = [tuple(words[i : i + 6]) for i in range(len(words) - 5)]
            if (1.0 - len(set(ngrams)) / max(1, len(ngrams))) > 0.30:
                return True
        tail = text[-240:]
        if len(tail) >= 120:
            chunk = tail[-30:]
            if tail.count(chunk) >= 4:
                return True
        return False

    @classmethod
    def classify_error(cls, cand: Dict[str, Any], exact_target: Optional[str], question_text: str) -> str:
        comp = str(cand.get("completion") or "")
        pred = str(cand.get("pred_answer") or "").strip()
        fmt = float(cand.get("fmt_reward", 0.0))
        max_hit = bool(cand.get("max_len_hit", False))

        if max_hit:
            return "MAX_LEN_TRUNCATED"
        if cls.has_repetition_loop(comp):
            return "DEGENERATION_LOOP"

        q_cjk = set(_CJK_RE.findall(question_text or ""))
        extra_cjk = sum(1 for ch in _CJK_RE.findall(comp) if ch not in q_cjk)
        if extra_cjk >= 2:
            return "CJK_GLITCH"
        if _ROLE_RE.search(comp.split("</think>", 1)[0] if "</think>" in comp else comp):
            return "ROLE_CONFUSION"
        if fmt < 0.0 or "</think>" not in comp:
            return "FORMAT_BROKEN"
        if not pred or pred in {"-", "None", "null", "Infinite", "\\text{Infinite}", "nan"}:
            return "EMPTY_OR_NON_NUMERIC"

        p_num = cls.parse_number(pred)
        t_num = cls.parse_number(exact_target)
        if p_num is not None and t_num is not None:
            if abs(p_num + t_num) <= 1e-4 and abs(t_num) > 1e-4:
                return "SIGN_ERROR"
            if abs(t_num) > 1e-6:
                ratio = abs(p_num / t_num)
                if any(abs(ratio - f) < 1e-3 for f in (10.0, 100.0, 0.1, 0.01)):
                    return "SCALE_10X_ERROR"
                rel_err = abs(p_num - t_num) / abs(t_num)
                if rel_err <= 0.15 or abs(p_num - t_num) <= 3.0:
                    return "NEAR_MISS_ARITHMETIC"
        return "WRONG_FORMULA_OR_LOGIC"

    @staticmethod
    def load_records(jsonl_path: str) -> Tuple[List[Dict[str, Any]], int]:
        records: List[Dict[str, Any]] = []
        bad_lines = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                    if isinstance(rec, dict) and "candidates" in rec:
                        records.append(rec)
                except json.JSONDecodeError:
                    bad_lines += 1
        return records, bad_lines

    @staticmethod
    def _agg_candidates(cands: List[Dict[str, Any]]) -> Dict[str, float]:
        n = len(cands)
        if n == 0:
            return {"n": 0, "acc": 0.0, "partial": 0.0, "rew": 0.0, "fmt_ok": 0.0, "max_len": 0.0, "len": 0.0, "think": 0.0}
        acc = sum(1 for c in cands if float(c.get("acc_reward", 0.0)) >= 0.99)
        partial = sum(1 for c in cands if 0.01 <= float(c.get("acc_reward", 0.0)) < 0.99)
        rew = sum(float(c.get("total_reward", 0.0)) for c in cands)
        fmt_ok = sum(1 for c in cands if float(c.get("fmt_reward", 0.0)) > 0.0)
        max_len = sum(1 for c in cands if bool(c.get("max_len_hit", False)))
        tot_len = sum(int(c.get("gen_len", 0)) for c in cands)
        tot_think = sum(int(c.get("think_len", 0)) for c in cands)
        return {
            "n": n,
            "acc": 100.0 * acc / n,
            "partial": 100.0 * partial / n,
            "rew": rew / n,
            "fmt_ok": 100.0 * fmt_ok / n,
            "max_len": 100.0 * max_len / n,
            "len": tot_len / n,
            "think": tot_think / n,
        }

    @classmethod
    def analyze(cls, records: List[Dict[str, Any]], n_buckets: int = 6) -> Dict[str, Any]:
        all_cands: List[Dict[str, Any]] = []
        persist_cands: List[Dict[str, Any]] = []
        clean_cands: List[Dict[str, Any]] = []

        rl_tags = Counter()
        eval_modes = Counter()
        error_types = Counter()
        topic_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"groups": 0, "pass_g": 0, "cands": []})
        lang_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"groups": 0, "pass_g": 0, "cands": []})
        src_stats: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"groups": 0, "pass_g": 0, "all_fail": 0, "all_ok": 0, "cands": [], "p_cands": [], "c_cands": []}
        )
        streak_buckets: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: {"p": [], "c": []})

        pass_g_cnt = 0
        all_fail_cnt = 0
        all_ok_cnt = 0

        hard_all_fail_examples: List[Dict[str, Any]] = []
        persist_regress_examples: List[Dict[str, Any]] = []
        persist_win_examples: List[Dict[str, Any]] = []

        for rec in records:
            cands = rec.get("candidates") or []
            if not cands:
                continue
            src = str(rec.get("source") or "unknown")
            emode = str(rec.get("eval_mode") or "unknown")
            rl_tag = str(rec.get("rl_tag") or "unknown").split("(", 1)[0]
            q_txt = str(rec.get("question_text") or "")
            ex_tgt = rec.get("exact_target")
            streak = int(rec.get("carry_streak", 0))

            rl_tags[rl_tag] += 1
            eval_modes[emode] += 1

            n_ok = sum(1 for c in cands if float(c.get("acc_reward", 0.0)) >= 0.99)
            is_pass = n_ok >= 1
            is_all_fail = n_ok == 0
            is_all_ok = n_ok == len(cands)

            pass_g_cnt += int(is_pass)
            all_fail_cnt += int(is_all_fail)
            all_ok_cnt += int(is_all_ok)

            p_sub = [c for c in cands if bool(c.get("is_persistent", False))]
            c_sub = [c for c in cands if not bool(c.get("is_persistent", False))]

            all_cands.extend(cands)
            persist_cands.extend(p_sub)
            clean_cands.extend(c_sub)

            s_rec = src_stats[src]
            s_rec["groups"] += 1
            s_rec["pass_g"] += int(is_pass)
            s_rec["all_fail"] += int(is_all_fail)
            s_rec["all_ok"] += int(is_all_ok)
            s_rec["cands"].extend(cands)
            s_rec["p_cands"].extend(p_sub)
            s_rec["c_cands"].extend(c_sub)

            lang = cls.detect_lang(q_txt)
            lang_stats[lang]["groups"] += 1
            lang_stats[lang]["pass_g"] += int(is_pass)
            lang_stats[lang]["cands"].extend(cands)

            for tp in cls.detect_topics(q_txt):
                topic_stats[tp]["groups"] += 1
                topic_stats[tp]["pass_g"] += int(is_pass)
                topic_stats[tp]["cands"].extend(cands)

            if p_sub and c_sub:
                sb_name = (
                    "0 (fresh)" if streak == 0 else
                    "1..3" if streak <= 3 else
                    "4..8" if streak <= 8 else
                    "9..16" if streak <= 16 else
                    "17+"
                )
                streak_buckets[sb_name]["p"].extend(p_sub)
                streak_buckets[sb_name]["c"].extend(c_sub)

                p_acc = sum(1 for c in p_sub if float(c.get("acc_reward", 0.0)) >= 0.99) / len(p_sub)
                c_acc = sum(1 for c in c_sub if float(c.get("acc_reward", 0.0)) >= 0.99) / len(c_sub)
                if c_acc >= 0.75 and p_acc == 0.0 and len(persist_regress_examples) < 15:
                    persist_regress_examples.append({
                        "mb": rec.get("microbatch_idx"),
                        "step": rec.get("step"),
                        "source": src,
                        "streak": streak,
                        "ctx_tok": rec.get("carry_accum_tokens"),
                        "question": q_txt[:220],
                        "target": ex_tgt,
                        "p_preds": [c.get("pred_answer") for c in p_sub],
                        "c_preds": [c.get("pred_answer") for c in c_sub],
                        "p_sample": (p_sub[0].get("completion") or "")[:320],
                    })
                elif p_acc >= 0.75 and c_acc == 0.0 and len(persist_win_examples) < 15:
                    persist_win_examples.append({
                        "mb": rec.get("microbatch_idx"),
                        "step": rec.get("step"),
                        "source": src,
                        "streak": streak,
                        "question": q_txt[:220],
                        "target": ex_tgt,
                        "p_preds": [c.get("pred_answer") for c in p_sub],
                        "c_preds": [c.get("pred_answer") for c in c_sub],
                    })

            if is_all_fail and len(hard_all_fail_examples) < 25:
                hard_all_fail_examples.append({
                    "mb": rec.get("microbatch_idx"),
                    "step": rec.get("step"),
                    "source": src,
                    "rl_tag": rec.get("rl_tag"),
                    "question": q_txt[:240],
                    "target": ex_tgt,
                    "preds": [c.get("pred_answer") for c in cands],
                    "sample_completion": (cands[0].get("completion") or "")[:360],
                })

            for c in cands:
                if float(c.get("acc_reward", 0.0)) < 0.5:
                    err_cat = cls.classify_error(c, ex_tgt, q_txt)
                    error_types[err_cat] += 1

        # Временные бакеты (динамика по ходу обучения)
        n_rec = len(records)
        b_cnt = max(1, min(int(n_buckets), n_rec))
        b_size = math.ceil(n_rec / b_cnt)
        timeline = []
        for bi in range(b_cnt):
            chunk = records[bi * b_size : (bi + 1) * b_size]
            if not chunk:
                continue
            c_all, c_p, c_c = [], [], []
            pg, af, grpo_act = 0, 0, 0
            for r in chunk:
                cs = r.get("candidates") or []
                if not cs:
                    continue
                c_all.extend(cs)
                c_p.extend(c for c in cs if bool(c.get("is_persistent", False)))
                c_c.extend(c for c in cs if not bool(c.get("is_persistent", False)))
                nok = sum(1 for c in cs if float(c.get("acc_reward", 0.0)) >= 0.99)
                pg += int(nok >= 1)
                af += int(nok == 0)
                if str(r.get("rl_tag", "")).startswith("grpo"):
                    grpo_act += 1
            ag_all = cls._agg_candidates(c_all)
            ag_p = cls._agg_candidates(c_p)
            ag_c = cls._agg_candidates(c_c)
            timeline.append({
                "mb_range": f"{chunk[0].get('microbatch_idx')}..{chunk[-1].get('microbatch_idx')}",
                "step_range": f"{chunk[0].get('step')}..{chunk[-1].get('step')}",
                "groups": len(chunk),
                "acc": ag_all["acc"],
                "pass_g": 100.0 * pg / max(1, len(chunk)),
                "all_fail": 100.0 * af / max(1, len(chunk)),
                "p_acc": ag_p["acc"],
                "c_acc": ag_c["acc"],
                "delta_pc": ag_p["acc"] - ag_c["acc"],
                "fmt_ok": ag_all["fmt_ok"],
                "max_len": ag_all["max_len"],
                "len": ag_all["len"],
                "grpo_act": 100.0 * grpo_act / max(1, len(chunk)),
            })

        # Тренд Early vs Late по каждому датасету (первая треть vs последняя треть)
        third = max(1, n_rec // 3)
        early_recs = records[:third]
        late_recs = records[-third:]
        early_by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        late_by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in early_recs:
            early_by_src[str(r.get("source") or "unknown")].extend(r.get("candidates") or [])
        for r in late_recs:
            late_by_src[str(r.get("source") or "unknown")].extend(r.get("candidates") or [])

        src_trends = []
        for src, s_rec in sorted(src_stats.items(), key=lambda kv: kv[1]["groups"], reverse=True):
            ag_all = cls._agg_candidates(s_rec["cands"])
            ag_p = cls._agg_candidates(s_rec["p_cands"])
            ag_c = cls._agg_candidates(s_rec["c_cands"])
            e_ag = cls._agg_candidates(early_by_src[src])
            l_ag = cls._agg_candidates(late_by_src[src])
            src_trends.append({
                "source": src,
                "groups": s_rec["groups"],
                "cands": int(ag_all["n"]),
                "acc": ag_all["acc"],
                "partial": ag_all["partial"],
                "pass_g": 100.0 * s_rec["pass_g"] / max(1, s_rec["groups"]),
                "all_fail": 100.0 * s_rec["all_fail"] / max(1, s_rec["groups"]),
                "all_ok": 100.0 * s_rec["all_ok"] / max(1, s_rec["groups"]),
                "p_acc": ag_p["acc"],
                "c_acc": ag_c["acc"],
                "delta_pc": ag_p["acc"] - ag_c["acc"],
                "fmt_ok": ag_all["fmt_ok"],
                "max_len": ag_all["max_len"],
                "len": ag_all["len"],
                "early_acc": e_ag["acc"] if e_ag["n"] > 0 else None,
                "late_acc": l_ag["acc"] if l_ag["n"] > 0 else None,
                "early_n": int(e_ag["n"]),
                "late_n": int(l_ag["n"]),
            })

        return {
            "meta": {
                "total_groups": len(records),
                "total_candidates": len(all_cands),
                "step_range": [records[0].get("step"), records[-1].get("step")] if records else [0, 0],
                "mb_range": [records[0].get("microbatch_idx"), records[-1].get("microbatch_idx")] if records else [0, 0],
                "time_range": [records[0].get("timestamp"), records[-1].get("timestamp")] if records else ["", ""],
            },
            "overall": {
                "all": cls._agg_candidates(all_cands),
                "persist": cls._agg_candidates(persist_cands),
                "clean": cls._agg_candidates(clean_cands),
                "pass_g_pct": 100.0 * pass_g_cnt / max(1, len(records)),
                "all_fail_pct": 100.0 * all_fail_cnt / max(1, len(records)),
                "all_ok_pct": 100.0 * all_ok_cnt / max(1, len(records)),
                "rl_tags": dict(rl_tags.most_common()),
                "eval_modes": dict(eval_modes.most_common()),
            },
            "timeline": timeline,
            "by_source": src_trends,
            "by_topic": [
                {
                    "topic": tp,
                    "groups": st["groups"],
                    "pass_g": 100.0 * st["pass_g"] / max(1, st["groups"]),
                    **cls._agg_candidates(st["cands"]),
                }
                for tp, st in sorted(topic_stats.items(), key=lambda kv: kv[1]["groups"], reverse=True)
            ],
            "by_lang": [
                {
                    "lang": lg,
                    "groups": st["groups"],
                    "pass_g": 100.0 * st["pass_g"] / max(1, st["groups"]),
                    **cls._agg_candidates(st["cands"]),
                }
                for lg, st in sorted(lang_stats.items(), key=lambda kv: kv[1]["groups"], reverse=True)
            ],
            "by_streak": [
                {
                    "streak_bucket": sb,
                    "p_acc": cls._agg_candidates(d["p"])["acc"],
                    "c_acc": cls._agg_candidates(d["c"])["acc"],
                    "delta_pc": cls._agg_candidates(d["p"])["acc"] - cls._agg_candidates(d["c"])["acc"],
                    "p_n": int(cls._agg_candidates(d["p"])["n"]),
                    "c_n": int(cls._agg_candidates(d["c"])["n"]),
                }
                for sb, d in streak_buckets.items()
            ],
            "error_taxonomy": dict(error_types.most_common()),
            "examples": {
                "hard_all_fail": hard_all_fail_examples,
                "persist_regress_vs_clean": persist_regress_examples,
                "persist_win_vs_clean": persist_win_examples,
            },
        }

    @staticmethod
    def render_markdown(rep: Dict[str, Any]) -> str:
        meta = rep["meta"]
        ov = rep["overall"]
        a_all = ov["all"]
        a_p = ov["persist"]
        a_c = ov["clean"]

        lines: List[str] = [
            "# Аналитический отчёт по `rollouts.jsonl` (Фаза 3 GRPO)\n",
            "## 1. Общая сводка",
            f"- **Охват:** `{meta['total_groups']}` групп (`{meta['total_candidates']}` траекторий) | "
            f"микробатчи `{meta['mb_range'][0]} .. {meta['mb_range'][1]}` | шаги `{meta['step_range'][0]} .. {meta['step_range'][1]}`",
            f"- **Время лога:** `{meta['time_range'][0]}` $\\to$ `{meta['time_range'][1]}`",
            f"- **Общая точность (Exact Acc):** **{a_all['acc']:.2f}%** (partial={a_all['partial']:.2f}%) | "
            f"**Pass@G:** **{ov['pass_g_pct']:.2f}%** | **All-Fail (0/G):** **{ov['all_fail_pct']:.2f}%** | **All-OK (G/G):** **{ov['all_ok_pct']:.2f}%**",
            f"- **PERSIST vs CLEAN:** `Acc = {a_p['acc']:.2f}%` vs `{a_c['acc']:.2f}%` (**Δ = {a_p['acc'] - a_c['acc']:+.2f}%**) | "
            f"`Rew = {a_p['rew']:.3f}` vs `{a_c['rew']:.3f}`",
            f"- **Формат и длина:** `FmtOK = {a_all['fmt_ok']:.1f}%` | `MaxLenHit = {a_all['max_len']:.2f}%` | "
            f"`AvgLen = {a_all['len']:.0f}` tok (`Think = {a_all['think']:.0f}` tok)",
            f"- **Режимы обновления (`rl_tag`):** `{ov['rl_tags']}`\n",
            "## 2. Динамика обучения по ходу лога",
            "| Микробатчи | Шаги | Групп | Acc% | Pass@G% | All-Fail% | Persist% | Clean% | Δ(P-C) | FmtOK% | MaxLen% | AvgLen | GRPO_Act% |",
            "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
        for row in rep["timeline"]:
            lines.append(
                f"| `{row['mb_range']}` | `{row['step_range']}` | {row['groups']} | "
                f"**{row['acc']:.1f}%** | {row['pass_g']:.1f}% | {row['all_fail']:.1f}% | "
                f"{row['p_acc']:.1f}% | {row['c_acc']:.1f}% | {row['delta_pc']:+.1f}% | "
                f"{row['fmt_ok']:.1f}% | {row['max_len']:.1f}% | {row['len']:.0f} | {row['grpo_act']:.1f}% |"
            )

        lines.extend([
            "\n## 3. Разбивка по датасетам (`source`) и тренд (ранняя 1/3 $\\to$ поздняя 1/3)",
            "| Датасет (`source`) | Групп | Acc% | Pass@G% | All-Fail% | Persist% | Clean% | Δ(P-C) | Early $\\to$ Late (Δ) | AvgLen |",
            "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ])
        for s in rep["by_source"]:
            if s["early_acc"] is not None and s["late_acc"] is not None and s["early_n"] >= 8 and s["late_n"] >= 8:
                tr_str = f"{s['early_acc']:.1f}% $\\to$ {s['late_acc']:.1f}% ({s['late_acc'] - s['early_acc']:+.1f}%)"
            else:
                tr_str = "мало данных"
            lines.append(
                f"| `{s['source']}` | {s['groups']} | **{s['acc']:.1f}%** | {s['pass_g']:.1f}% | {s['all_fail']:.1f}% | "
                f"{s['p_acc']:.1f}% | {s['c_acc']:.1f}% | {s['delta_pc']:+.1f}% | {tr_str} | {s['len']:.0f} |"
            )

        lines.extend([
            "\n## 4. Разбивка по математическим темам и языкам",
            "| Тема / Тип задачи | Групп | Acc% | Pass@G% | FmtOK% | MaxLen% | AvgLen |",
            "|:---|:---:|:---:|:---:|:---:|:---:|:---:|",
        ])
        for tp in rep["by_topic"]:
            lines.append(
                f"| {tp['topic']} | {tp['groups']} | **{tp['acc']:.1f}%** | {tp['pass_g']:.1f}% | "
                f"{tp['fmt_ok']:.1f}% | {tp['max_len']:.1f}% | {tp['len']:.0f} |"
            )

        lines.append("\n**По языкам:** " + " | ".join(
            f"`{l['lang']}`: Acc=**{l['acc']:.1f}%** (Pass@G={l['pass_g']:.1f}%, n={int(l['n'])})"
            for l in rep["by_lang"]
        ))

        lines.extend([
            "\n## 5. Влияние длины цепочки памяти (`carry_streak`: PERSIST vs CLEAN)",
            "| `carry_streak` | Кандидатов (P/C) | Persist Acc% | Clean Acc% | Δ(P - C) |",
            "|:---:|:---:|:---:|:---:|:---:|",
        ])
        order_map = {"0 (fresh)": 0, "1..3": 1, "4..8": 2, "9..16": 3, "17+": 4}
        for sb in sorted(rep["by_streak"], key=lambda x: order_map.get(x["streak_bucket"], 99)):
            lines.append(
                f"| `{sb['streak_bucket']}` | {sb['p_n']}/{sb['c_n']} | "
                f"**{sb['p_acc']:.1f}%** | {sb['c_acc']:.1f}% | {sb['delta_pc']:+.1f}% |"
            )

        tot_err = sum(rep["error_taxonomy"].values())
        lines.extend([
            "\n## 6. Таксономия ошибок (по всем неуспешным кандидатам)",
            "| Тип ошибки | Кол-во | Доля среди ошибок | Описание |",
            "|:---|:---:|:---:|:---|",
        ])
        err_desc = {
            "WRONG_FORMULA_OR_LOGIC": "Формат верный, но неверная формула (напр. НОД вместо НОК) или ход решения",
            "NEAR_MISS_ARITHMETIC": "Близкое число (ошибка на ±1..3 или <=15% в арифметике)",
            "MAX_LEN_TRUNCATED": "Упёрлась в лимит max_new_tokens, не успев закрыть </think>",
            "FORMAT_BROKEN": "Сломан формат (нет </think> или нет \\boxed{...})",
            "DEGENERATION_LOOP": "Зацикливание / повтор фразы или формулы",
            "EMPTY_OR_NON_NUMERIC": "Пустой ответ, '-', 'Infinite' или текст вместо числа",
            "SIGN_ERROR": "Ошибка только в знаке (-X вместо X)",
            "SCALE_10X_ERROR": "Ошибка на порядок (×10 / ×100 / %)",
            "CJK_GLITCH": "Срыв в иероглифы (CJK)",
            "ROLE_CONFUSION": "Галлюцинация смены роли (User: / Assistant:)",
        }
        for et, cnt in rep["error_taxonomy"].items():
            lines.append(f"| `{et}` | {cnt} | {100.0 * cnt / max(1, tot_err):.1f}% | {err_desc.get(et, '')} |")

        lines.append("\n## 7. Примеры системных провалов (All-Fail: 0 из G верных)")
        for ex in rep["examples"]["hard_all_fail"][:10]:
            q_one = ex["question"].replace("\n", " ")
            lines.append(
                f"- **[mb #{ex['mb']} | `{ex['source']}` | `{ex['rl_tag']}`]** `{q_one}` $\\to$ "
                f"Эталон: `{ex['target']}` | Ответы группы: `{ex['preds']}`"
            )

        if rep["examples"]["persist_regress_vs_clean"]:
            lines.append("\n## 8. Примеры деградации PERSIST (CLEAN решил >=75%, PERSIST — 0%)")
            for ex in rep["examples"]["persist_regress_vs_clean"][:8]:
                q_one = ex["question"].replace("\n", " ")
                lines.append(
                    f"- **[mb #{ex['mb']} | streak={ex['streak']} (ctx={ex['ctx_tok']} tok) | `{ex['source']}`]** "
                    f"`{q_one}` $\\to$ Эталон: `{ex['target']}` | PERSIST=`{ex['p_preds']}` vs CLEAN=`{ex['c_preds']}`"
                )

        return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Анализ rollouts.jsonl Фазы 3 GRPO")
    parser.add_argument(
        "--jsonl",
        type=str,
        default=r"E:\FirstProj\RWKV_Extended\logs\phase3_v2\exp_009_phase3_v46_g8_fast\rollouts.jsonl",
        help="Путь к rollouts.jsonl",
    )
    parser.add_argument("--out_dir", type=str, default=None, help="Куда сохранить отчёты (по умолчанию рядом с jsonl)")
    parser.add_argument("--buckets", type=int, default=6, help="Число временных интервалов для таблицы динамики")
    args = parser.parse_args()

    if not os.path.exists(args.jsonl):
        raise FileNotFoundError(f"Файл не найден: {args.jsonl}")

    records, bad_lines = RolloutAnalyzer.load_records(args.jsonl)
    if not records:
        print("В файле нет валидных записей.")
        return

    report = RolloutAnalyzer.analyze(records, n_buckets=args.buckets)
    md_text = RolloutAnalyzer.render_markdown(report)

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.jsonl))
    os.makedirs(out_dir, exist_ok=True)
    md_path = os.path.join(out_dir, "analysis_report.md")
    json_path = os.path.join(out_dir, "analysis_summary.json")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(md_text)
    if bad_lines > 0:
        print(f"[Note] Пропущено повреждённых/недописанных строк: {bad_lines}")
    print(f"[Saved] Markdown-отчёт: {md_path}")
    print(f"[Saved] JSON-сводка:    {json_path}")


if __name__ == "__main__":
    main()