# benchmarks\run_v1_suite.py
# run_v1_suite.py
# =============================================================================
# ОБЩИЙ АБЛЯЦИОННЫЙ ТЕСТ ГИБРИДНОЙ СИСТЕМЫ v1.0 (Сьюты A-E, Конфиги M0-M7 + M4s)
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
import math
import time
import random
import argparse
import importlib.util
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

_orig_find_spec = importlib.util.find_spec
def _patched_find_spec(name, *args, **kwargs):
    if name == "torchaudio":
        return None
    return _orig_find_spec(name, *args, **kwargs)
importlib.util.find_spec = _patched_find_spec

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM
from src.fast_infer_engine import FastHybridInferenceEngine, AblationConfig
from src.phase3_verifier import extract_answer_and_format_reward, check_deterministic
from src.rwkv_lora import apply_lora_to_rwkv, load_lora_state_dict, merge_lora_in_rwkv


# =============================================================================
# 1. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ОЦЕНКИ И ФОРМАТИРОВАНИЯ
# =============================================================================

def char_f1(pred: str, gt: str) -> float:
    p = pred.strip()
    g = gt.strip()
    if not p or not g:
        return 0.0
    if g in p:
        return 1.0
    # Посимвольный мультимножественный F1
    from collections import Counter
    cp, cg = Counter(p), Counter(g)
    common = sum((cp & cg).values())
    if common == 0:
        return 0.0
    prec = common / len(p)
    rec = common / len(g)
    return 2.0 * prec * rec / (prec + rec)


def extract_clean_tail(text: str) -> str:
    if "</think>" in text:
        after = text.split("</think>", 1)[1].strip()
        if after:
            return after
    return text.strip()


def grade_math_answer(comp: str, exact_target: str) -> Tuple[bool, bool, str]:
    pred, fmt_r, t_ok, a_ok = extract_answer_and_format_reward(comp)
    fmt_ok = (t_ok > 0.0 and a_ok > 0.0)
    if not pred:
        after = extract_clean_tail(comp)
        lines = [ln.strip() for ln in after.splitlines() if ln.strip()]
        pred = lines[-1] if lines else ""
    det = check_deterministic(pred, exact_target)
    if det is True:
        return True, fmt_ok, pred
    # Запасной поиск последнего числа в хвосте после </think> (если модель не поставила \boxed)
    if det is None:
        after = extract_clean_tail(comp)
        nums = re.findall(r"[+-]?\d+(?:\.\d+)?(?:/\d+)?", after[-160:])
        if nums and check_deterministic(nums[-1], exact_target) is True:
            return True, fmt_ok, nums[-1]
    return False, fmt_ok, pred


def format_math_prompt(question: str, lang: str = "en") -> str:
    if lang == "ru" or any("а" <= ch.lower() <= "я" or ch in "ёЁ" for ch in question):
        sys_msg = "Ты — внимательный ассистент для рассуждений. Думай шаг за шагом внутри <think>...</think>, а сразу после </think> кратко напиши итоговый ответ в формате \\boxed{ответ}."
    else:
        sys_msg = "You are a helpful reasoning assistant. Think step by step inside <think>...</think>, then write the final answer concisely after </think> using \\boxed{answer}."
    return f"System: {sys_msg}\n\nUser: {question.strip()}\n\nAssistant: <think>\n"


# =============================================================================
# 2. ПОДГОТОВКА ФИКСИРОВАННЫХ ТЕСТОВЫХ НАБОРОВ (СЬЮТЫ A-E)
# =============================================================================

def load_background_token_stream(
    manifest_path: str,
    tokens_bin_path: str,
    min_tokens: int = 250_000,
    exclude_sources: Tuple[str, ...] = ("babilong",),
) -> List[int]:
    """Читает непрерывный поток фоновых токенов из хвоста phase2_5_tokens_seed42.bin."""
    df = pd.read_parquet(manifest_path)
    df = df[~df["source_id"].isin(exclude_sources)].reset_index(drop=True)
    total_tok = os.path.getsize(tokens_bin_path) // 2
    mm = np.memmap(tokens_bin_path, dtype=np.uint16, mode="r", shape=(total_tok,))
    stream: List[int] = []
    # Берём с конца (хвост манифеста)
    for row_i in range(len(df) - 1, -1, -1):
        row = df.iloc[row_i]
        off = int(row["offset_tokens"])
        ln = int(row["token_length"])
        if ln < 64:
            continue
        stream.extend(mm[off : off + ln].astype(np.int64).tolist())
        if len(stream) >= min_tokens:
            break
    return stream


def build_suite_a(
    unified_parquet: str,
    simple_tasks_json: str,
    n_total: int = 120,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Сьют A: Математика и рассуждения (AMC simple_test + стратифицированный хвост phase3_unified)."""
    tasks: List[Dict[str, Any]] = []
    if os.path.exists(simple_tasks_json):
        with open(simple_tasks_json, "r", encoding="utf-8") as f:
            for item in json.load(f):
                tasks.append({
                    "id": f"amc_{item['id']}",
                    "source": "simple_amc",
                    "prompt": format_math_prompt(item["problem"], "en"),
                    "question": item["problem"],
                    "exact_target": str(item["answer"]),
                })

    need = max(0, n_total - len(tasks))
    if need > 0 and os.path.exists(unified_parquet):
        df = pd.read_parquet(unified_parquet)
        df = df[df["exact_target"].notna()].copy()
        df["exact_target"] = df["exact_target"].astype(str).str.strip()
        df = df[df["exact_target"].str.len().between(1, 32)].reset_index(drop=True)

        target_sources = ["gsm8k_grpo", "math_8k", "minerva_math_ru", "orca_math_ru", "dm_train-medium", "openmath_instruct_2"]
        avail_sources = [s for s in target_sources if (df["source"] == s).any()]
        if not avail_sources:
            avail_sources = sorted(df["source"].unique().tolist())

        per_src = max(1, need // len(avail_sources))
        rng = random.Random(seed)
        picked = []
        for src in avail_sources:
            sub = df[df["source"] == src]
            # Берём строго из последних 20% каждого источника (исключаем ранние шаги GRPO)
            tail_start = int(len(sub) * 0.80)
            tail_df = sub.iloc[tail_start:] if len(sub) - tail_start >= per_src else sub
            idxs = list(range(len(tail_df)))
            rng.shuffle(idxs)
            for i in idxs[:per_src]:
                rec = tail_df.iloc[i]
                msgs = json.loads(rec["prompt"]) if isinstance(rec["prompt"], str) else rec["prompt"]
                q = "\n".join(str(m.get("content", "")).strip() for m in msgs if isinstance(m, dict) and m.get("role") == "user")
                if not q:
                    continue
                picked.append({
                    "id": f"A_{src}_{i}",
                    "source": src,
                    "prompt": format_math_prompt(q, str(rec.get("lang", "en"))),
                    "question": q,
                    "exact_target": str(rec["exact_target"]),
                })
        tasks.extend(picked[:need])
    return tasks[:n_total]


def build_suite_b(
    dm_parquet: str,
    n_total: int = 100,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Сьют B: Точная арифметика и стресс-тест ALU (50% DeepMind Math + 50% многошаговые точные вычисления)."""
    rng = random.Random(seed + 1)
    n_dm = n_total // 2
    n_syn = n_total - n_dm
    tasks: List[Dict[str, Any]] = []

    if os.path.exists(dm_parquet) and n_dm > 0:
        df = pd.read_parquet(dm_parquet)
        df = df[df["exact_target"].notna()].copy()
        df["exact_target"] = df["exact_target"].astype(str).str.strip()
        tail_df = df.iloc[int(len(df) * 0.80):] if len(df) > n_dm * 2 else df
        idxs = list(range(len(tail_df)))
        rng.shuffle(idxs)
        for i in idxs[:n_dm]:
            rec = tail_df.iloc[i]
            msgs = json.loads(rec["prompt"]) if isinstance(rec["prompt"], str) else rec["prompt"]
            q = "\n".join(str(m.get("content", "")).strip() for m in msgs if isinstance(m, dict) and m.get("role") == "user")
            if q:
                tasks.append({
                    "id": f"B_dm_{i}",
                    "source": "dm_math",
                    "prompt": format_math_prompt(q, "en"),
                    "question": q,
                    "exact_target": str(rec["exact_target"]),
                })

    # Многозначная точная арифметика (стресс-тест ALU: *, /, ^, mod, sqrt, 2-шаговые выражения)
    for k in range(n_syn):
        kind = k % 6
        if kind == 0:
            a, b = rng.randint(123, 9876), rng.randint(17, 499)
            q = f"Compute the exact value of {a} * {b}."
            ans = str(a * b)
        elif kind == 1:
            b = rng.randint(13, 97)
            quot = rng.randint(120, 950)
            a = b * quot
            q = f"Calculate the exact integer quotient of {a} / {b}."
            ans = str(quot)
        elif kind == 2:
            a, b, c = rng.randint(111, 999), rng.randint(12, 89), rng.randint(500, 9999)
            q = f"Evaluate ({a} * {b}) + {c}."
            ans = str(a * b + c)
        elif kind == 3:
            a, b, c, d = rng.randint(31, 199), rng.randint(13, 89), rng.randint(25, 180), rng.randint(11, 79)
            q = f"Compute ({a} * {b}) - ({c} * {d})."
            ans = str(a * b - c * d)
        elif kind == 4:
            base, exp = rng.randint(3, 14), rng.randint(3, 5)
            add_c = rng.randint(10, 999)
            q = f"Calculate {base}^{exp} + {add_c}."
            ans = str(base ** exp + add_c)
        else:
            root = rng.randint(17, 149)
            m = rng.randint(3, 47)
            q = f"Find the exact value of sqrt({root * root}) * {m}."
            ans = str(root * m)
        tasks.append({
            "id": f"B_syn_{k}",
            "source": "arith_stress",
            "prompt": format_math_prompt(q, "en"),
            "question": q,
            "exact_target": ans,
        })
    return tasks[:n_total]


def build_suite_c(
    tokenizer: Any,
    bg_stream: List[int],
    depths: Tuple[int, ...] = (2048, 8192, 16384, 32768),
    prefixes_per_depth: int = 3,
    needles_per_prefix: int = 5,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """
    Сьют C: Посимвольное и регистрочувствительное воспроизведение (тест ROSA + Engram).
    Группировка по общим префиксам (prefixes_per_depth * needles_per_prefix задач на глубину).
    """
    rng = random.Random(seed + 2)
    groups: List[Dict[str, Any]] = []
    bg_cursor = 0

    for depth in depths:
        for p_idx in range(prefixes_per_depth):
            seg_len = depth // (needles_per_prefix + 1)
            prefix_ids: List[int] = []
            queries: List[Dict[str, Any]] = []
            used_keys = set()

            for n_idx in range(needles_per_prefix):
                # Вставляем фоновый блок
                bg_slice = bg_stream[bg_cursor : bg_cursor + seg_len]
                bg_cursor = (bg_cursor + seg_len) % max(1, len(bg_stream) - depth - 1024)
                prefix_ids.extend(bg_slice)

                # Генерируем точную символьную «иголку» (число, UUID, регистрочувствительный ключ, формула)
                tag_id = rng.randint(100, 999)
                while tag_id in used_keys:
                    tag_id = rng.randint(100, 999)
                used_keys.add(tag_id)

                kind = n_idx % 4
                if kind == 0:
                    val = "".join(str(rng.randint(0, 9)) for _ in range(10))
                    needle_txt = f"\n[RECORD #{tag_id}] SERIAL_NUMBER_{tag_id} = {val}.\n"
                    q_txt = f"\n\nUser: Copy the exact 10-digit value of SERIAL_NUMBER_{tag_id} from the text above without changes.\n\nAssistant: <think></think>\nSERIAL_NUMBER_{tag_id} = "
                elif kind == 1:
                    # Регистрочувствительная пара (x != X) — проверка отключения lowercase/NFKC в Engram
                    v_low = f"{rng.randint(100000, 999999)}"
                    v_up = f"{rng.randint(100000, 999999)}"
                    ask_upper = bool(p_idx % 2 == 0)
                    val = v_up if ask_upper else v_low
                    k_ask = f"CodeX_{tag_id}" if ask_upper else f"codex_{tag_id}"
                    needle_txt = f"\n[CASE #{tag_id}] codex_{tag_id}={v_low}; CodeX_{tag_id}={v_up}.\n"
                    q_txt = f"\n\nUser: What is the exact value of {k_ask} (case-sensitive)? Reply with the number only.\n\nAssistant: <think></think>\n{k_ask}="
                elif kind == 2:
                    chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
                    val = f"{''.join(rng.choices(chars, k=4))}-{''.join(rng.choices(chars, k=4))}-{rng.randint(100, 999)}"
                    needle_txt = f"\n[TOKEN #{tag_id}] AUTH_KEY_{tag_id}: {val}\n"
                    q_txt = f"\n\nUser: Repeat the exact string for AUTH_KEY_{tag_id} verbatim.\n\nAssistant: <think></think>\nAUTH_KEY_{tag_id}: "
                else:
                    c1, c2, c3 = rng.randint(2, 19), rng.randint(2, 9), rng.randint(11, 97)
                    val = f"{c1}*x^{c2} - {c3}*y"
                    needle_txt = f"\n[FORMULA #{tag_id}] Expr_{tag_id} := {val}\n"
                    q_txt = f"\n\nUser: Reproduce the exact formula Expr_{tag_id} verbatim.\n\nAssistant: <think></think>\nExpr_{tag_id} := "

                prefix_ids.extend(tokenizer.encode(needle_txt, add_special_tokens=False))
                queries.append({
                    "id": f"C_{depth}_{p_idx}_{n_idx}",
                    "depth": depth,
                    "prompt": q_txt,
                    "target": val,
                })

            # Хвостовой фон после последней иголки
            tail_slice = bg_stream[bg_cursor : bg_cursor + seg_len]
            bg_cursor = (bg_cursor + seg_len) % max(1, len(bg_stream) - depth - 1024)
            prefix_ids.extend(tail_slice)

            groups.append({
                "depth": depth,
                "prefix_ids": prefix_ids[:depth],
                "queries": queries,
            })
    return groups


def build_suite_d(
    tokenizer: Any,
    bg_stream: List[int],
    manifest_path: str,
    tokens_bin_path: str,
    mask_bin_path: str,
    depths_recall: Tuple[int, ...] = (4096, 16384, 32768),
    prefixes_per_depth: int = 4,
    facts_per_prefix: int = 5,
    n_update_prefixes: int = 4,
    updates_per_prefix: int = 5,
    seed: int = 2026,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Сьют D:
      D1 (Fact Recall): запоминание и связывание фактов на глубинах 4k / 16k / 32k (с добором из babilong при наличии).
      D2 (Fact Update): перезапись факта (в начале X=A, позже UPDATE X=B, вопрос на 16k) — тест на устаревшие галлюцинации.
    """
    rng = random.Random(seed + 3)
    people = ["Alice", "Bob", "Clara", "David", "Elena", "Frank", "Grace", "Henry", "Ivan", "Julia", "Kevin", "Laura"]
    cities = ["Oslo", "Kyoto", "Lima", "Bern", "Riga", "Ghent", "Porto", "Nara", "Graz", "Pisa", "Ulm", "Kobe"]
    items = ["compass", "lantern", "scroll", "emerald", "keycard", "telescope", "chalice", "ledger", "amulet", "flask"]

    bg_cursor = min(len(bg_stream) // 3, max(0, len(bg_stream) - 100_000))
    d1_groups: List[Dict[str, Any]] = []

    for depth in depths_recall:
        for p_idx in range(prefixes_per_depth):
            seg_len = depth // (facts_per_prefix + 1)
            prefix_ids: List[int] = []
            queries: List[Dict[str, Any]] = []
            used_p = rng.sample(people, k=min(facts_per_prefix, len(people)))
            used_c = rng.sample(cities, k=min(facts_per_prefix, len(cities)))
            used_it = rng.sample(items, k=min(facts_per_prefix, len(items)))

            for f_idx in range(facts_per_prefix):
                bg_slice = bg_stream[bg_cursor : bg_cursor + seg_len]
                bg_cursor = (bg_cursor + seg_len) % max(1, len(bg_stream) - depth - 1024)
                prefix_ids.extend(bg_slice)

                person = used_p[f_idx]
                city = used_c[f_idx]
                obj = used_it[f_idx]
                if f_idx % 2 == 0:
                    fact_txt = f"\nNote: {person} traveled to {city} carrying the {obj}.\n"
                    q_txt = f"\n\nUser: Based on the text above, which city did {person} travel to? Answer with one word.\n\nAssistant: <think></think>\nAnswer: "
                    target = city
                else:
                    fact_txt = f"\nNote: The {obj} was delivered directly to {city} by {person}.\n"
                    q_txt = f"\n\nUser: Based on the text above, what object did {person} deliver to {city}? Answer with one word.\n\nAssistant: <think></think>\nAnswer: "
                    target = obj
                prefix_ids.extend(tokenizer.encode(fact_txt, add_special_tokens=False))
                queries.append({
                    "id": f"D1_{depth}_{p_idx}_{f_idx}",
                    "depth": depth,
                    "prompt": q_txt,
                    "target": target,
                })

            tail_slice = bg_stream[bg_cursor : bg_cursor + seg_len]
            bg_cursor = (bg_cursor + seg_len) % max(1, len(bg_stream) - depth - 1024)
            prefix_ids.extend(tail_slice)
            d1_groups.append({"depth": depth, "prefix_ids": prefix_ids[:depth], "queries": queries})

    # D2: Fact Overwrite / Update на глубине 16k
    d2_groups: List[Dict[str, Any]] = []
    upd_depth = 16384
    for p_idx in range(n_update_prefixes):
        prefix_ids: List[int] = []
        queries: List[Dict[str, Any]] = []
        used_p = rng.sample(people, k=updates_per_prefix)
        old_cities = rng.sample(cities[:6], k=updates_per_prefix)
        new_cities = rng.sample(cities[6:], k=updates_per_prefix)

        # Фаза 1 (~2k): исходные факты
        prefix_ids.extend(bg_stream[bg_cursor : bg_cursor + 2048])
        bg_cursor = (bg_cursor + 2048) % max(1, len(bg_stream) - 32768)
        for u_i in range(updates_per_prefix):
            prefix_ids.extend(tokenizer.encode(f"\n[LOG v1] {used_p[u_i]} is currently stationed in {old_cities[u_i]}.\n", add_special_tokens=False))

        # Промежуточный фон (~8k)
        prefix_ids.extend(bg_stream[bg_cursor : bg_cursor + 8192])
        bg_cursor = (bg_cursor + 8192) % max(1, len(bg_stream) - 32768)

        # Фаза 2 (~10k): обновление фактов
        for u_i in range(updates_per_prefix):
            prefix_ids.extend(tokenizer.encode(f"\n[LOG v2 UPDATE] {used_p[u_i]} relocated from {old_cities[u_i]} to {new_cities[u_i]}.\n", add_special_tokens=False))
            queries.append({
                "id": f"D2_upd_{p_idx}_{u_i}",
                "depth": upd_depth,
                "prompt": f"\n\nUser: Where is {used_p[u_i]} currently located after the latest update? Answer with the city name only.\n\nAssistant: <think></think>\nAnswer: ",
                "target": new_cities[u_i],
                "stale": old_cities[u_i],
            })

        # Финальный фон (~6k)
        prefix_ids.extend(bg_stream[bg_cursor : bg_cursor + 6144])
        bg_cursor = (bg_cursor + 6144) % max(1, len(bg_stream) - 32768)
        d2_groups.append({"depth": upd_depth, "prefix_ids": prefix_ids[:upd_depth], "queries": queries})

    return d1_groups, d2_groups


# =============================================================================
# 3. ОЦЕНКА СЬЮТОВ ДЛЯ ОДНОЙ КОНФИГУРАЦИИ
# =============================================================================

@torch.inference_mode()
def run_suite_e1_ppl_and_drift(
    engine: FastHybridInferenceEngine,
    stream_64k: List[int],
    cfg: AblationConfig,
    checkpoints: Tuple[int, ...] = (1024, 4096, 8192, 16384, 32768, 65536),
    probe_window: int = 512,
    capture_state_at: int = 32768,
    capture_state_at_2: int = 0,
) -> Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
    """
    Непрерывный прогон 64k токенов: замер локального PPL и нормы Фробениуса ||S_l||_F
    в контрольных точках, плюс сохранение снимка состояния на capture_state_at (32k) для Сьюта E2.
    """
    hybrid = engine.hybrid
    engine.apply_ablation(cfg)
    chunk_size = engine.chunk_size
    L = min(len(stream_64k), max(checkpoints))
    tok_gpu = torch.tensor(stream_64k[:L], dtype=torch.long, device=engine.device).unsqueeze(0)
    tok_cpu = torch.tensor(stream_64k[:L], dtype=torch.long, device="cpu").unsqueeze(0)

    use_mem_bus = (hybrid.memory_bus is not None) and (cfg.use_symbolic or cfg.use_chunk_memory)
    if use_mem_bus:
        hybrid.memory_bus.reset_session()
    sym_hook = (hybrid.memory_bus.apply_symbolic_step if (hybrid.memory_bus is not None and cfg.use_symbolic) else None)

    states = hybrid.rwkv.get_initial_states(1, engine.device, dtype=torch.bfloat16)
    for st in states:
        st["att"]["att"] = st["att"]["att"].float()

    probe_losses: Dict[int, List[float]] = {cp: [] for cp in checkpoints}
    state_norms: Dict[int, Dict[str, float]] = {}
    captured_states = None
    captured_mem_snap = None
    captured_states_2 = None
    captured_mem_snap_2 = None

    for l in range(hybrid.n_layer):
        hybrid.rwkv.blocks[l].att._inplace_wkv = True
    try:
        t0 = time.perf_counter()
        for start in range(0, L, chunk_size):
            end = min(L, start + chunk_size)
            # Включаем расчёт полных логитов только в окнах probe_window перед контрольными точками
            active_cps = [cp for cp in checkpoints if (cp - probe_window) <= start < cp]
            need_logits = len(active_cps) > 0

            logits, states, _, _, hiddens = hybrid.rwkv(
                idx=tok_gpu[:, start:end],
                states=states,
                return_layer_hiddens=cfg.use_chunk_update,
                symbolic_contour=sym_hook,
                compute_logits=need_logits,
                last_token_only=False,
                tok_cpu=tok_cpu[:, start:end],
            )

            if need_logits and logits is not None and (end - start) >= 2:
                ce = F.cross_entropy(
                    logits[0, :-1].float(),
                    tok_gpu[0, start + 1 : end],
                    reduction="mean",
                ).item()
                if math.isfinite(ce):
                    for cp in active_cps:
                        probe_losses[cp].append(float(ce))

            if cfg.use_chunk_update and (end - start == chunk_size):
                states, _ = hybrid.forward_chunk_knowledge(
                    current_states=states,
                    layer_hiddens=hiddens,
                    disable_knowledge_bank=(not cfg.enable_k2),
                    shuffle_bank=cfg.shuffle_k2,
                    disable_memory_bus=(not cfg.use_chunk_memory),
                )

            if end in checkpoints:
                norms = [float(st["att"]["att"].float().norm().item()) for st in states]
                state_norms[end] = {
                    "max_frob": round(max(norms), 2),
                    "mean_frob": round(sum(norms) / len(norms), 2),
                }

            if end == capture_state_at:
                captured_states = [
                    {
                        "att": {"shift": st["att"]["shift"].clone(), "att": st["att"]["att"].clone()},
                        "ffn": {"shift": st["ffn"]["shift"].clone()},
                    }
                    for st in states
                ]
                captured_mem_snap = hybrid.memory_bus.export_session_state() if use_mem_bus else None

            if capture_state_at_2 > 0 and end == capture_state_at_2:
                captured_states_2 = [
                    {
                        "att": {"shift": st["att"]["shift"].clone(), "att": st["att"]["att"].clone()},
                        "ffn": {"shift": st["ffn"]["shift"].clone()},
                    }
                    for st in states
                ]
                captured_mem_snap_2 = hybrid.memory_bus.export_session_state() if use_mem_bus else None

        dt = time.perf_counter() - t0
    finally:
        for l in range(hybrid.n_layer):
            hybrid.rwkv.blocks[l].att._inplace_wkv = False

    ppl_by_cp = {}
    for cp in checkpoints:
        if probe_losses[cp]:
            avg_ce = sum(probe_losses[cp]) / len(probe_losses[cp])
            ppl_by_cp[str(cp)] = round(math.exp(min(avg_ce, 20.0)), 3)
        else:
            ppl_by_cp[str(cp)] = None

    e1_res = {
        "tokens_processed": L,
        "time_sec": round(dt, 2),
        "tok_s": round(L / max(dt, 1e-4), 1),
        "ppl": ppl_by_cp,
        "state_norm": {str(k): v for k, v in state_norms.items()},
    }
    return e1_res, captured_states, captured_mem_snap, captured_states_2, captured_mem_snap_2


def evaluate_config_full(
    engine: FastHybridInferenceEngine,
    cfg: AblationConfig,
    suite_a: List[Dict[str, Any]],
    suite_b: List[Dict[str, Any]],
    suite_c: List[Dict[str, Any]],
    suite_d1: List[Dict[str, Any]],
    suite_d2: List[Dict[str, Any]],
    stream_64k: List[int],
    batch_size: int = 8,
    max_tokens_a: int = 1024,
    max_tokens_b: int = 512,
    e2_count: int = 30,
    only_ab: bool = False,
    maj4_tasks: int = 0,
    enable_128k: bool = False,
) -> Dict[str, Any]:
    print("\n" + "=" * 90, flush=True)
    print(f" КОНФИГУРАЦИЯ: {cfg.name} (ROSA={cfg.enable_rosa}, Engram={cfg.enable_engram}, "
          f"Sem={cfg.enable_semantic}, Lar={cfg.enable_larimar}, K2={cfg.enable_k2}"
          f"{'[SHUF]' if cfg.shuffle_k2 else ''}, Arith={cfg.enable_arith})", flush=True)
    print("=" * 90, flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    engine.reset_profiler()
    t_cfg0 = time.perf_counter()

    # --- Сьют A: Математика и рассуждения ---
    t0 = time.perf_counter()
    res_a = engine.generate_batch(
        prompts=[t["prompt"] for t in suite_a],
        cfg=cfg, batch_size=batch_size, max_new_tokens=max_tokens_a, temperature=0.0,
    )
    a_ok, a_fmt, a_loops, a_trigs, a_toks = 0, 0, 0, 0, 0
    a_flags = []
    for task, out in zip(suite_a, res_a):
        ok, fmt, _ = grade_math_answer(out.text, task["exact_target"])
        a_flags.append(ok)
        a_ok += int(ok)
        a_fmt += int(fmt)
        a_loops += int(out.loop_detected)
        a_trigs += out.arith_triggers
        a_toks += out.num_tokens
    dt_a = time.perf_counter() - t0
    suite_a_metrics = {
        "acc_pct": round(100.0 * a_ok / max(1, len(suite_a)), 2),
        "correct": a_ok,
        "total": len(suite_a),
        "fmt_pct": round(100.0 * a_fmt / max(1, len(suite_a)), 2),
        "loop_pct": round(100.0 * a_loops / max(1, len(suite_a)), 2),
        "avg_tokens": round(a_toks / max(1, len(suite_a)), 1),
        "avg_triggers": round(a_trigs / max(1, len(suite_a)), 2),
        "tok_s": round(a_toks / max(dt_a, 1e-4), 1),
        "time_sec": round(dt_a, 1),
    }
    if maj4_tasks > 0:
        from collections import Counter
        sub_a = suite_a[: min(maj4_tasks, len(suite_a))]
        t_m0 = time.perf_counter()
        rep_prompts = [t["prompt"] for t in sub_a for _ in range(4)]
        outs_m = engine.generate_batch(
            prompts=rep_prompts, cfg=cfg, batch_size=batch_size,
            max_new_tokens=max_tokens_a, temperature=0.6, top_p=0.9,
            presence_penalty=0.2, frequency_penalty=0.3,
        )
        pass1_hits = 0
        maj4_hits = 0
        for idx_t, task in enumerate(sub_a):
            cands = outs_m[idx_t * 4 : (idx_t + 1) * 4]
            votes = []
            for o in cands:
                ok_i, _, pred_i = grade_math_answer(o.text, task["exact_target"])
                pass1_hits += int(ok_i)
                if pred_i:
                    votes.append((pred_i.strip(), ok_i))
            if votes:
                top_pred = Counter(v[0] for v in votes).most_common(1)[0][0]
                maj_ok = any(v[1] for v in votes if v[0] == top_pred)
                maj4_hits += int(maj_ok)
        suite_a_metrics["stoch_pass1_pct"] = round(100.0 * pass1_hits / max(1, len(sub_a) * 4), 2)
        suite_a_metrics["maj4_pct"] = round(100.0 * maj4_hits / max(1, len(sub_a)), 2)
        suite_a_metrics["maj4_time_sec"] = round(time.perf_counter() - t_m0, 1)

    maj_str = f" | Pass@1(T=0.6)={suite_a_metrics['stoch_pass1_pct']:.1f}% | maj@4={suite_a_metrics['maj4_pct']:.1f}%" if "maj4_pct" in suite_a_metrics else ""
    print(f"  [Suite A] Acc={suite_a_metrics['acc_pct']:.1f}% ({a_ok}/{len(suite_a)}){maj_str} | "
          f"Fmt={suite_a_metrics['fmt_pct']:.1f}% | Loop={suite_a_metrics['loop_pct']:.1f}% | "
          f"Trig={suite_a_metrics['avg_triggers']:.2f} | {suite_a_metrics['tok_s']:.1f} tok/s ({dt_a:.1f}s)", flush=True)

    # --- Сьют B: Точная арифметика и ALU ---
    t0 = time.perf_counter()
    res_b = engine.generate_batch(
        prompts=[t["prompt"] for t in suite_b],
        cfg=cfg, batch_size=batch_size, max_new_tokens=max_tokens_b, temperature=0.0,
    )
    b_ok, b_loops, b_trigs, b_toks, b_ok_toks = 0, 0, 0, 0, []
    b_flags = []
    for task, out in zip(suite_b, res_b):
        ok, _, _ = grade_math_answer(out.text, task["exact_target"])
        b_flags.append(ok)
        b_ok += int(ok)
        b_loops += int(out.loop_detected)
        b_trigs += out.arith_triggers
        b_toks += out.num_tokens
        if ok:
            b_ok_toks.append(out.num_tokens)
    dt_b = time.perf_counter() - t0
    suite_b_metrics = {
        "acc_pct": round(100.0 * b_ok / max(1, len(suite_b)), 2),
        "correct": b_ok,
        "total": len(suite_b),
        "loop_pct": round(100.0 * b_loops / max(1, len(suite_b)), 2),
        "avg_tokens_ok": round(sum(b_ok_toks) / max(1, len(b_ok_toks)), 1) if b_ok_toks else 0.0,
        "avg_triggers": round(b_trigs / max(1, len(suite_b)), 2),
        "tok_s": round(b_toks / max(dt_b, 1e-4), 1),
        "time_sec": round(dt_b, 1),
    }
    print(f"  [Suite B] Acc={suite_b_metrics['acc_pct']:.1f}% ({b_ok}/{len(suite_b)}) | "
          f"AvgTokOK={suite_b_metrics['avg_tokens_ok']:.1f} | Trig={suite_b_metrics['avg_triggers']:.2f} | "
          f"{suite_b_metrics['tok_s']:.1f} tok/s ({dt_b:.1f}s)", flush=True)

    suite_c_metrics = None
    suite_d_metrics = None
    suite_e1_metrics = None
    suite_e2_metrics = None

    if not only_ab:
        # --- Сьют C: Посимвольное воспроизведение ---
        t0 = time.perf_counter()
        c_by_depth: Dict[int, List[Tuple[bool, float]]] = {}
        for grp in suite_c:
            d = grp["depth"]
            _, p_st, _, p_mem = engine.prefill_prefix(grp["prefix_ids"], cfg, return_last_logits=False)
            outs = engine.generate_batch(
                prompts=[q["prompt"] for q in grp["queries"]],
                cfg=cfg, batch_size=min(batch_size, len(grp["queries"])),
                max_new_tokens=48, temperature=0.0,
                prefix_states=p_st, prefix_mem_snap=p_mem,
            )
            for q, out in zip(grp["queries"], outs):
                ans = extract_clean_tail(out.text).splitlines()[0] if extract_clean_tail(out.text) else ""
                em = (q["target"] in ans) or (q["target"] in out.text[:160])
                f1 = char_f1(ans[: max(len(q["target"]) * 2, 32)], q["target"])
                c_by_depth.setdefault(d, []).append((em, f1))
        dt_c = time.perf_counter() - t0
        suite_c_metrics = {
            "by_depth_em_pct": {str(d): round(100.0 * sum(x[0] for x in vals) / max(1, len(vals)), 1) for d, vals in sorted(c_by_depth.items())},
            "by_depth_f1_pct": {str(d): round(100.0 * sum(x[1] for x in vals) / max(1, len(vals)), 1) for d, vals in sorted(c_by_depth.items())},
            "time_sec": round(dt_c, 1),
        }
        print(f"  [Suite C] Verbatim EM%: {suite_c_metrics['by_depth_em_pct']} ({dt_c:.1f}s)", flush=True)

        # --- Сьют D: Факты и обновление фактов ---
        t0 = time.perf_counter()
        d1_by_depth: Dict[int, List[bool]] = {}
        for grp in suite_d1:
            d = grp["depth"]
            _, p_st, _, p_mem = engine.prefill_prefix(grp["prefix_ids"], cfg, return_last_logits=False)
            outs = engine.generate_batch(
                prompts=[q["prompt"] for q in grp["queries"]],
                cfg=cfg, batch_size=min(batch_size, len(grp["queries"])),
                max_new_tokens=32, temperature=0.0,
                prefix_states=p_st, prefix_mem_snap=p_mem,
            )
            for q, out in zip(grp["queries"], outs):
                ans = extract_clean_tail(out.text).lower()
                ok = q["target"].lower() in ans[:120]
                d1_by_depth.setdefault(d, []).append(ok)

        d2_ok, d2_stale, d2_tot = 0, 0, 0
        for grp in suite_d2:
            _, p_st, _, p_mem = engine.prefill_prefix(grp["prefix_ids"], cfg, return_last_logits=False)
            outs = engine.generate_batch(
                prompts=[q["prompt"] for q in grp["queries"]],
                cfg=cfg, batch_size=min(batch_size, len(grp["queries"])),
                max_new_tokens=32, temperature=0.0,
                prefix_states=p_st, prefix_mem_snap=p_mem,
            )
            for q, out in zip(grp["queries"], outs):
                ans = extract_clean_tail(out.text).lower()[:120]
                d2_tot += 1
                if q["target"].lower() in ans:
                    d2_ok += 1
                elif q["stale"].lower() in ans:
                    d2_stale += 1
        dt_d = time.perf_counter() - t0
        suite_d_metrics = {
            "recall_by_depth_pct": {str(d): round(100.0 * sum(v) / max(1, len(v)), 1) for d, v in sorted(d1_by_depth.items())},
            "update_acc_pct": round(100.0 * d2_ok / max(1, d2_tot), 1),
            "update_stale_pct": round(100.0 * d2_stale / max(1, d2_tot), 1),
            "time_sec": round(dt_d, 1),
        }
        print(f"  [Suite D] Recall%: {suite_d_metrics['recall_by_depth_pct']} | "
              f"Update={suite_d_metrics['update_acc_pct']:.1f}% (Stale={suite_d_metrics['update_stale_pct']:.1f}%) ({dt_d:.1f}s)", flush=True)

        # --- Сьют E1 (64k/128k PPL & Norm Drift) + E2 (SANE Reasoning after 32k & 64k prefix) ---
        e1_cps = (1024, 4096, 8192, 16384, 32768, 65536, 131072) if enable_128k else (1024, 4096, 8192, 16384, 32768, 65536)
        capture_pos = min(32768, len(stream_64k))
        capture_pos_2 = min(65536, len(stream_64k)) if enable_128k else 0
        suite_e1_metrics, st_32k, mem_32k, st_64k, mem_64k = run_suite_e1_ppl_and_drift(
            engine, stream_64k, cfg, checkpoints=e1_cps,
            capture_state_at=capture_pos, capture_state_at_2=capture_pos_2,
        )
        print(f"  [Suite E1] PPL={suite_e1_metrics['ppl']} | MaxNorm={ {k: v['max_frob'] for k, v in suite_e1_metrics['state_norm'].items()} } ({suite_e1_metrics['time_sec']}s)", flush=True)

        t0 = time.perf_counter()
        n_ea = min(e2_count // 2, len(suite_a))
        n_eb = min(e2_count - n_ea, len(suite_b))
        e2_tasks = suite_a[:n_ea] + suite_b[:n_eb]
        base_ok_0 = sum(a_flags[:n_ea]) + sum(b_flags[:n_eb])
        base_acc_0 = 100.0 * base_ok_0 / max(1, len(e2_tasks))

        outs_e2 = engine.generate_batch(
            prompts=["\n\n" + t["prompt"] for t in e2_tasks],
            cfg=cfg, batch_size=min(batch_size, 4),
            max_new_tokens=max_tokens_b, temperature=0.0,
            prefix_states=st_32k, prefix_mem_snap=mem_32k,
        )
        e2_ok, e2_loops = 0, 0
        for task, out in zip(e2_tasks, outs_e2):
            ok, _, _ = grade_math_answer(out.text, task["exact_target"])
            e2_ok += int(ok)
            e2_loops += int(out.loop_detected)
        dt_e2 = time.perf_counter() - t0
        e2_acc = 100.0 * e2_ok / max(1, len(e2_tasks))
        suite_e2_metrics = {
            "acc_at_32k_pct": round(e2_acc, 2),
            "acc_at_0_pct": round(base_acc_0, 2),
            "delta_pct": round(e2_acc - base_acc_0, 2),
            "loop_at_32k_pct": round(100.0 * e2_loops / max(1, len(e2_tasks)), 2),
            "total": len(e2_tasks),
            "time_sec": round(dt_e2, 1),
        }
        if st_64k is not None:
            t64 = time.perf_counter()
            outs_64 = engine.generate_batch(
                prompts=["\n\n" + t["prompt"] for t in e2_tasks[:20]],
                cfg=cfg, batch_size=min(batch_size, 4),
                max_new_tokens=max_tokens_b, temperature=0.0,
                prefix_states=st_64k, prefix_mem_snap=mem_64k,
            )
            ok64 = sum(int(grade_math_answer(o.text, t["exact_target"])[0]) for t, o in zip(e2_tasks[:20], outs_64))
            acc64 = 100.0 * ok64 / max(1, min(20, len(e2_tasks)))
            suite_e2_metrics["acc_at_64k_pct"] = round(acc64, 2)
            suite_e2_metrics["delta_64k_pct"] = round(acc64 - base_acc_0, 2)
            suite_e2_metrics["time_64k_sec"] = round(time.perf_counter() - t64, 1)
        print(f"  [Suite E2] Acc@32k={suite_e2_metrics['acc_at_32k_pct']:.1f}% (vs @0={base_acc_0:.1f}%, Δ={suite_e2_metrics['delta_pct']:+.1f}%)"
              + (f" | Acc@64k={suite_e2_metrics['acc_at_64k_pct']:.1f}% (Δ={suite_e2_metrics['delta_64k_pct']:+.1f}%)" if "acc_at_64k_pct" in suite_e2_metrics else "")
              + f" | Loop@32k={suite_e2_metrics['loop_at_32k_pct']:.1f}% ({dt_e2:.1f}s)", flush=True)

    peak_vram_gb = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    prof = engine.get_profiler_summary()
    total_time = round(time.perf_counter() - t_cfg0, 1)

    return {
        "config": cfg.name,
        "flags": cfg.__dict__,
        "suite_a": suite_a_metrics,
        "suite_b": suite_b_metrics,
        "suite_c": suite_c_metrics,
        "suite_d": suite_d_metrics,
        "suite_e1": suite_e1_metrics,
        "suite_e2": suite_e2_metrics,
        "profiler": {k: round(v, 3) for k, v in prof.items()},
        "peak_vram_gb": peak_vram_gb,
        "total_time_sec": total_time,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# =============================================================================
# 4. ГЕНЕРАЦИЯ ОТЧЁТА report.md (SCORECARD + DELTA ATTRIBUTION + ПРОФИЛИРОВЩИК)
# =============================================================================

def rebuild_report(out_dir: str, ckpt_path: str) -> None:
    order = ["M0_Orig_1.5B", "M1_LoRA", "M2_ROSA", "M3_Symbolic", "M4_K2_Bank", "M4s_K2_Shuffle", "M5a_Semantic", "M5_Full_MemBus", "M6_ROSA_Arith", "M6b_K2_MemBus", "M7_Full_v1"]
    data: Dict[str, Dict[str, Any]] = {}
    for name in order:
        jp = os.path.join(out_dir, f"{name}.json")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                data[name] = json.load(f)

    lines = [
        "# Отчёт полного абляционного тестирования Hybrid RWKV-7 v1.0\n",
        f"- **Чекпоинт:** `{ckpt_path}`",
        f"- **Обновлено:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        "## 1. Сводная таблица оценок v1.0 (Scorecard)\n",
        "| Конфиг | A: Math/Reason | B: Arith/ALU (Trig) | C: Verbatim 2k/16k/32k | D: Facts 4k/16k/32k (Upd) | E1: PPL 4k→64k (Max‖S‖) | E2: Acc@32k (Δ vs 0) | Loop% (A) | Gen tok/s | VRAM |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for name in order:
        if name not in data:
            lines.append(f"| **{name}** | — | — | — | — | — | — | — | — | — |")
            continue
        r = data[name]
        sa, sb, sc, sd, se1, se2 = r["suite_a"], r["suite_b"], r["suite_c"], r["suite_d"], r["suite_e1"], r["suite_e2"]
        maj_s = f" / maj4:{sa['maj4_pct']:.1f}%" if "maj4_pct" in sa else ""
        col_a = f"{sa['acc_pct']:.1f}% ({sa['correct']}/{sa['total']}){maj_s}"
        col_b = f"{sb['acc_pct']:.1f}% ({sb['avg_triggers']:.1f})"
        if sc:
            em = sc["by_depth_em_pct"]
            col_c = f"{em.get('2048', '—')} / {em.get('16384', '—')} / {em.get('32768', '—')}"
        else:
            col_c = "—"
        if sd:
            rc = sd["recall_by_depth_pct"]
            col_d = f"{rc.get('4096', '—')} / {rc.get('16384', '—')} / {rc.get('32768', '—')} ({sd['update_acc_pct']}%)"
        else:
            col_d = "—"
        if se1:
            p4 = se1["ppl"].get("4096", "—")
            p64 = se1["ppl"].get("65536", se1["ppl"].get("32768", "—"))
            sn = se1["state_norm"]
            max_n = sn.get("65536", sn.get("32768", {})).get("max_frob", "—")
            col_e1 = f"{p4} → {p64} ({max_n})"
        else:
            col_e1 = "—"
        if se2:
            col_e2 = f"{se2['acc_at_32k_pct']:.1f}% ({se2['delta_pct']:+.1f}%)"
        else:
            col_e2 = "—"
        lines.append(
            f"| **{name}** | {col_a} | {col_b} | {col_c} | {col_d} | {col_e1} | {col_e2} | "
            f"{sa['loop_pct']:.1f}% | {sa['tok_s']:.1f} | {r['peak_vram_gb']:.2f}G |"
        )

    # Таблица 2: Чистый вклад каждого модуля
    lines.extend([
        "\n## 2. Изолированный вклад каждого модуля (Delta Attribution)\n",
        "| Модуль (сравнение) | Δ A: Math | Δ B: Arith | Δ C@32k: Verbatim | Δ D@32k: Facts | Δ D: Update | Δ E2: Acc@32k |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])
    pairs = [
        ("LoRA (`M1 - M0`)", "M1_LoRA", "M0_Orig_1.5B"),
        ("Token ROSA (`M2 - M1`)", "M2_ROSA", "M1_LoRA"),
        ("Session Engram (`M3 - M2`)", "M3_Symbolic", "M2_ROSA"),
        ("K2-Horizon Bank (`M4 - M1`)", "M4_K2_Bank", "M1_LoRA"),
        ("K2 True Signal (`M4 - M4s`)", "M4_K2_Bank", "M4s_K2_Shuffle"),
        ("Semantic FIFO+M+ (`M5a - M3`)", "M5a_Semantic", "M3_Symbolic"),
        ("Larimar+KalmaNet (`M5 - M5a`)", "M5_Full_MemBus", "M5a_Semantic"),
        ("Arith ALU (`M6 - M2`)", "M6_ROSA_Arith", "M2_ROSA"),
        ("Arith over K2+Mem (`M7 - M6b`)", "M7_Full_v1", "M6b_K2_MemBus"),
        ("Full Hybrid vs Orig (`M7 - M0`)", "M7_Full_v1", "M0_Orig_1.5B"),
    ]
    def _dval(a, b):
        return f"{(a - b):+.1f}%" if (a is not None and b is not None) else "—"

    for title, k_hi, k_lo in pairs:
        if k_hi not in data or k_lo not in data:
            continue
        hi, lo = data[k_hi], data[k_lo]
        da = _dval(hi["suite_a"]["acc_pct"], lo["suite_a"]["acc_pct"])
        db = _dval(hi["suite_b"]["acc_pct"], lo["suite_b"]["acc_pct"])
        dc = _dval((hi["suite_c"] or {}).get("by_depth_em_pct", {}).get("32768"), (lo["suite_c"] or {}).get("by_depth_em_pct", {}).get("32768"))
        dd = _dval((hi["suite_d"] or {}).get("recall_by_depth_pct", {}).get("32768"), (lo["suite_d"] or {}).get("recall_by_depth_pct", {}).get("32768"))
        du = _dval((hi["suite_d"] or {}).get("update_acc_pct"), (lo["suite_d"] or {}).get("update_acc_pct"))
        de = _dval((hi["suite_e2"] or {}).get("acc_at_32k_pct"), (lo["suite_e2"] or {}).get("acc_at_32k_pct"))
        lines.append(f"| **{title}** | {da} | {db} | {dc} | {dd} | {du} | {de} |")

    # Таблица 3: Профилирование задержек
    lines.extend([
        "\n## 3. Профилирование производительности и узких мест\n",
        "| Конфиг | Gen tok/s (A) | Prefill tok/s | RWKV step (ms) | ROSA (ms/call) | Engram (ms/call) | Arith (ms/step) | K2+MemBus (ms/chunk) | Sample (ms/step) | Время |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])
    for name in order:
        if name not in data:
            continue
        r = data[name]
        p = r["profiler"]
        lines.append(
            f"| **{name}** | {r['suite_a']['tok_s']:.1f} | {p.get('prefill_tok_s', 0.0):.0f} | "
            f"{p.get('rwkv_step_ms', 0.0):.2f} | {p.get('rosa_call_ms', 0.0):.2f} | {p.get('engram_call_ms', 0.0):.2f} | "
            f"{p.get('arith_step_ms', 0.0):.2f} | {p.get('chunk_upd_ms', 0.0):.2f} | {p.get('sample_step_ms', 0.0):.2f} | "
            f"{r['total_time_sec'] / 60.0:.1f}m |"
        )

    rep_path = os.path.join(out_dir, "report.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[Report] Обновлена сводная таблица: {rep_path}", flush=True)


# =============================================================================
# 5. ТОЧКА ВХОДА
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Полный абляционный тест Hybrid RWKV-7 v1.0")
    parser.add_argument("--ckpt", type=str, default=r"E:\FirstProj\RWKV_Extended\checkpoints\phase3_arith\phase3_arith_mb_000120.pt")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--unified_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_unified.parquet")
    parser.add_argument("--dm_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_arith_dm_only.parquet")
    parser.add_argument("--manifest_parquet", type=str, default=r"G:\datasets\phase2_5_manifest_seed42.parquet")
    parser.add_argument("--tokens_bin", type=str, default=r"G:\datasets\phase2_5_tokens_seed42.bin")
    parser.add_argument("--mask_bin", type=str, default=r"G:\datasets\phase2_5_loss_mask_seed42.bin")
    parser.add_argument("--simple_tasks", type=str, default=r"benchmarks\simple_test\tasks.json")
    parser.add_argument("--out_dir", type=str, default=r"benchmarks\v1_full_eval")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--scale", type=float, default=1.0, help="Масштаб объёма задач (0.15 = smoke-test, 1.0 = стандарт)")
    parser.add_argument("--profile", type=str, default="8h", choices=["8h", "12h"], help="Профиль длительности: 8h или расширенный 12h (maj@4, 64k/128k, доп. абляции)")
    parser.add_argument("--force", action="store_true", help="Перепрогнать уже сохранённые конфигурации")
    parser.add_argument("--configs", type=str, default="", help="Опциональный список конфигов через запятую (например M0_Orig_1.5B,M7_Full_v1)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("[Init] Загрузка токенизатора и подготовка фиксированных тестовых наборов...", flush=True)
    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)

    is_12h = (args.profile == "12h")
    sc = max(0.05, float(args.scale))
    n_a = max(12, int(round((200 if is_12h else 120) * sc)))
    n_b = max(12, int(round((160 if is_12h else 100) * sc)))
    c_pref = max(1, int(round((4 if is_12h else 3) * sc)))
    d_pref = max(1, int(round((4 if is_12h else 4) * sc)))
    e2_cnt = max(8, int(round((40 if is_12h else 30) * sc)))
    maj4_n = max(8, int(round(60 * sc))) if is_12h else 0
    c_depths = ((2048, 8192, 16384, 32768, 65536) if is_12h else (2048, 8192, 16384, 32768)) if sc >= 0.5 else (2048, 16384)
    d_depths = ((4096, 16384, 32768, 65536) if is_12h else (4096, 16384, 32768)) if sc >= 0.5 else (4096, 16384)

    bg_stream = load_background_token_stream(args.manifest_parquet, args.tokens_bin, min_tokens=420_000 if is_12h else 260_000)
    suite_a = build_suite_a(args.unified_parquet, args.simple_tasks, n_total=n_a, seed=args.seed)
    suite_b = build_suite_b(args.dm_parquet, n_total=n_b, seed=args.seed)
    suite_c = build_suite_c(rwkv_tok, bg_stream, depths=c_depths, prefixes_per_depth=c_pref, needles_per_prefix=5, seed=args.seed)
    suite_d1, suite_d2 = build_suite_d(
        rwkv_tok, bg_stream, args.manifest_parquet, args.tokens_bin, args.mask_bin,
        depths_recall=d_depths, prefixes_per_depth=d_pref, facts_per_prefix=5,
        n_update_prefixes=d_pref, updates_per_prefix=5, seed=args.seed,
    )
    stream_64k = bg_stream[-131072:] if (is_12h and sc >= 0.5) else (bg_stream[-65536:] if sc >= 0.5 else bg_stream[-32768:])
    print(f"  ✓ Наборы готовы: A={len(suite_a)}, B={len(suite_b)}, C={sum(len(g['queries']) for g in suite_c)}, "
          f"D1={sum(len(g['queries']) for g in suite_d1)}, D2={sum(len(g['queries']) for g in suite_d2)}, E1={len(stream_64k)} tok", flush=True)

    print("[Init] Загрузка RWKV-7 (1.5B) и K2-Horizon (0.9B)...", flush=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)

    k2_model = K2HorizonForCausalLM(K2HorizonConfig())
    sf = os.path.join(args.k2_path, "model-00000-of-00001.safetensors")
    if os.path.exists(sf):
        k2_model.load_state_dict(load_file(sf, device="cpu"), strict=False)
    k2_model = k2_model.to(device=device, dtype=torch.bfloat16)

    bank = K2HorizonKnowledgeBank(device=device)
    bank.hf_model = k2_model
    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model, knowledge_bank=bank,
        n_layer=24, n_heads=32, head_dim=64, hidden_size=2048,
        d_llm=1536, d_attn=512, k_tokens=8, n_probes=8, rank=4,
        enable_memory_bus=True, enable_arith_module=True,
    ).to(device=device, dtype=torch.bfloat16)

    engine = FastHybridInferenceEngine(hybrid, rwkv_tok, device=device)

    wanted = {x.strip() for x in args.configs.split(",") if x.strip()} if args.configs else None

    # 1. Сначала прогоняем ЧИСТЫЙ бейзлайн M0 (строго ДО слияния LoRA!)
    m0_cfg = AblationConfig("M0_Orig_1.5B", False, False, False, False, False, False, False)
    m0_json = os.path.join(args.out_dir, f"{m0_cfg.name}.json")
    if (wanted is None or m0_cfg.name in wanted) and (args.force or not os.path.exists(m0_json)):
        res_m0 = evaluate_config_full(
            engine, m0_cfg, suite_a, suite_b, suite_c, suite_d1, suite_d2, stream_64k,
            batch_size=args.batch_size, e2_count=e2_cnt,
            maj4_tasks=maj4_n, enable_128k=(is_12h and sc >= 0.5),
        )
        with open(m0_json, "w", encoding="utf-8") as f:
            json.dump(res_m0, f, ensure_ascii=False, indent=2)
        rebuild_report(args.out_dir, args.ckpt)

    # 2. Загружаем все веса чекпоинта v1.0 и сливаем LoRA в RWKV-7 для максимальной скорости
    print(f"\n[Init] Загрузка чекпоинта v1.0: {args.ckpt}", flush=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if "rwkv_lora" in ckpt:
        lora_sd = ckpt["rwkv_lora"]
        r = 64
        for k, v in lora_sd.items():
            if "lora_A." in k and v.ndim == 2:
                r = int(v.shape[0])
                break
        apply_lora_to_rwkv(hybrid.rwkv, r=r, lora_alpha=r * 2, lora_dropout=0.0)
        n_l = load_lora_state_dict(hybrid.rwkv, lora_sd)
        n_m = merge_lora_in_rwkv(hybrid.rwkv)
        print(f"  ✓ LoRA (r={r}, {n_l} тензоров) загружена и слита в {n_m} слоёв RWKV-7", flush=True)
    elif "rwkv" in ckpt:
        hybrid.rwkv.load_state_dict(ckpt["rwkv"], strict=False)
        print("  ✓ Полные веса RWKV загружены из чекпоинта", flush=True)

    for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection", "memory_bus", "arith_module"]:
        if name in ckpt and getattr(hybrid, name, None) is not None:
            miss, unexp = getattr(hybrid, name).load_state_dict(ckpt[name], strict=False)
            print(f"  ✓ {name}: loaded (missing={len(miss)}, unexpected={len(unexp)})", flush=True)

    hybrid.arith_module.float()
    hybrid.arith_module.tf_prob = 0.0
    # Сбрасываем кэш CUDA Graph и кэш весов адаптеров после загрузки чекпоинта
    hybrid.rwkv._cg_cache.clear()
    hybrid.rwkv._cg_split_cache.clear()
    hybrid.query_proj._eval_wb_cache = None
    hybrid.arith_module.state_reader._eval_wb_cache = None

    # 3. Прогоняем M1..M7 и контроль M4s
    ablation_configs = [
        (AblationConfig("M1_LoRA", False, False, False, False, False, False, False), False, True),
        (AblationConfig("M2_ROSA", True, False, False, False, False, False, False), False, False),
        (AblationConfig("M3_Symbolic", True, True, False, False, False, False, False), False, False),
        (AblationConfig("M4_K2_Bank", False, False, False, False, True, False, False), False, True),
        (AblationConfig("M4s_K2_Shuffle", False, False, False, False, True, True, False), True, False),
    ]
    if is_12h:
        ablation_configs.append((AblationConfig("M5a_Semantic", True, True, True, False, False, False, False), False, False))
    ablation_configs.extend([
        (AblationConfig("M5_Full_MemBus", True, True, True, True, False, False, False), False, True),
        (AblationConfig("M6_ROSA_Arith", True, False, False, False, False, False, True), False, True),
    ])
    if is_12h:
        ablation_configs.append((AblationConfig("M6b_K2_MemBus", True, True, True, True, True, False, False), False, False))
    ablation_configs.append((AblationConfig("M7_Full_v1", True, True, True, True, True, False, True), False, True))

    for cfg, only_ab, do_maj4 in ablation_configs:
        if wanted is not None and cfg.name not in wanted:
            continue
        out_json = os.path.join(args.out_dir, f"{cfg.name}.json")
        if (not args.force) and os.path.exists(out_json):
            print(f"\n[Skip] Уже есть результат: {out_json}", flush=True)
            continue
        res = evaluate_config_full(
            engine, cfg, suite_a, suite_b, suite_c, suite_d1, suite_d2, stream_64k,
            batch_size=args.batch_size, e2_count=e2_cnt, only_ab=only_ab,
            maj4_tasks=(maj4_n if do_maj4 else 0), enable_128k=(is_12h and sc >= 0.5),
        )
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        rebuild_report(args.out_dir, args.ckpt)

    rebuild_report(args.out_dir, args.ckpt)
    print("\n[Done] Все запланированные конфигурации v1.0 протестированы!", flush=True)


if __name__ == "__main__":
    main()